"""Replay saved SDK candidates through identity association without inference.

Legacy extraction files retained only their previously selected hand slots.
This tool therefore cannot recover candidates discarded by that extractor.
It preserves every retained candidate's numerical observations exactly.
"""
from __future__ import annotations

import argparse
from collections import deque
from copy import deepcopy
from dataclasses import asdict, is_dataclass
import hashlib
import json
import logging
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
LOG = logging.getLogger('evaluate_hand_identity')

OBSERVATION_FIELDS = ('keypoints', 'raw_keypoints', 'point_valid_mask', 'scores',
    'normalized_landmarks', 'relative_z_normalized', 'world_landmarks_m_diagnostic',
    'handedness_label', 'handedness_score', 'point_confidence_available')


def json_safe(value: Any):
    if isinstance(value, dict):
        return {str(k):json_safe(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if hasattr(value, 'tolist'):
        return json_safe(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def file_sha256(path: str | Path) -> str:
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda:stream.read(1<<20), b''):
            digest.update(data)
    return digest.hexdigest()


def reconstruct_candidates(row: dict) -> tuple[list[dict], dict[str, dict]]:
    """Recover retained original SDK payloads, not invented missing hands.

    A source ID identifies the exact old observation record, even if the new
    association chooses a different identity. Null/outside-image coordinates
    are retained and never replaced from another frame.
    """
    candidates=[]
    originals={}
    for slot, hand in row.get('hands', {}).items():
        if not hand.get('detected', hand.get('hand_detected', False)):
            continue
        normalized=hand.get('normalized_landmarks')
        if not isinstance(normalized, list) or len(normalized)!=21 or any(
                not isinstance(point, list) or len(point)!=3 for point in normalized):
            raise ValueError(f'Legacy frame{row.get("frame_index")} {slot} lacks21normalizedxyz; cannot reconstruct original candidate')
        source_id='legacy-slot:'+slot
        candidates.append({'normalized_landmarks':deepcopy(normalized),
            'handedness_label':hand.get('handedness_label'),
            'handedness_score':hand.get('handedness_score'),
            'world_landmarks_m_diagnostic':deepcopy(hand.get('world_landmarks_m_diagnostic')),
            'source_candidate_id':source_id})
        originals[source_id]={'slot':slot, 'hand':deepcopy(hand)}
    return candidates, originals


def preserve_observations(assigned: dict, originals: dict, selected_hands: tuple[str,...]) -> tuple[dict, list[dict]]:
    """Use tracker identities, while carrying the exact saved observations."""
    from ego_hand_pipeline.tracking import missing_hand
    hands={side:missing_hand(side) for side in selected_hands}
    changes=[]
    used=set()
    for side in selected_hands:
        new=assigned.get(side, {})
        if not new.get('detected', new.get('hand_detected', False)):
            # Keep identity rejection diagnostics, but never the last pixels.
            for key,value in new.items():
                if key.startswith('identity_') or key in ('assigned_side','trajectory_id','anatomical_side_verified','relabeled','rejected_reasons'):
                    hands[side][key]=deepcopy(value)
            continue
        source_id=new.get('source_candidate_id')
        if source_id not in originals:
            raise ValueError(f'Identity tracker returned unknown source_candidate_id={source_id!r}')
        if source_id in used:
            raise ValueError('One saved SDK candidate cannot supply both hand identities')
        used.add(source_id)
        original=originals[source_id]
        hand=deepcopy(original['hand'])
        hand['original_hand_id']=hand.get('hand_id')
        hand['original_track_id']=hand.get('track_id')
        hand.update(hand_id=side, track_id=new.get('track_id', side), assigned_side=side,
            source_candidate_id=source_id, original_source_slot=original['slot'],
            original_sdk_label=hand.get('handedness_label'),
            original_sdk_score=hand.get('handedness_score'),
            identity_source=new.get('identity_source'), identity_margin=new.get('identity_margin'),
            rejected_reasons=deepcopy(new.get('rejected_reasons', [])))
        for key,value in new.items():
            if key.startswith('identity_') or key in ('trajectory_id','anatomical_side_verified','relabeled'):
                hand[key]=deepcopy(value)
        for field in OBSERVATION_FIELDS:
            if hand.get(field)!=original['hand'].get(field):
                raise AssertionError(f'Replay altered original {field}')
        hands[side]=hand
        changes.append({'source_candidate_id':source_id, 'original_slot':original['slot'],
            'original_sdk_label':hand.get('handedness_label'), 'assigned_side':side,
            'changed_original_slot':original['slot']!=side,
            'disagrees_with_sdk_label':str(hand.get('handedness_label')).lower()!=side,
            'identity_source':hand.get('identity_source'),'trajectory_id':hand.get('trajectory_id')})
    return hands, changes


def _contains_reason(value, token):
    if isinstance(value, dict):
        return any(_contains_reason(v, token) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_reason(v, token) for v in value)
    return isinstance(value, str) and token in value.lower()


def replay_camera(source: dict, output_root: str | Path, settings: dict | None=None,
                  *, tracker_factory=None, max_frames: int | None=None) -> tuple[dict, dict]:
    """Stream one camera in capture order using one independent tracker."""
    import numpy as np
    if tracker_factory is None:
        from ego_hand_pipeline.hand_identity import HandIdentityTracker
        tracker_factory=HandIdentityTracker
    settings=deepcopy(settings or {})
    tracker=tracker_factory(settings)
    effective=getattr(tracker,'settings',settings)
    effective=asdict(effective)if is_dataclass(effective)else deepcopy(effective)
    selected=tuple(source.get('selected_hands', ('right','left')))
    resolution=list(source['resolution'])
    camera=source['camera_id']
    target=Path(output_root)/camera
    source_frames=Path(source['frames_path']).resolve()
    if target.resolve()==source_frames.parent or source_frames.parent in target.resolve().parents:
        raise ValueError('Replay output must be isolated from the original observation directory')
    target.mkdir(parents=True, exist_ok=True)
    final=target/'frames.jsonl';partial=target/'frames.partial.jsonl';manifest_path=target/'manifest.json'
    if final.exists() or manifest_path.exists():
        raise FileExistsError(f'Refusing to overwrite replay results: {target}')
    full_domain=bool(source.get('rectification', {}).get('strict_valid_mask_all_true'))
    if source.get('rectification', {}).get('R_rectification') and not full_domain:
        raise ValueError('Legacy remap domain is not fully valid; replay needs the original domain mask')
    domain=np.ones((resolution[1],resolution[0]),bool) if full_domain else None
    statistics={'camera_id':camera,'frames':0,'retained_legacy_candidates':0,'assigned_candidates':0,
        'changed_original_slot_count':0,'assigned_sdk_label_disagreement_count':0,
        'dropped_retained_candidates':0,'frames_with_ambiguity_diagnostic':0,
        'initialization_diagnostic_frames':0,'initialized_tracks_count':0,
        'reinitialized_tracks_count':0,'expired_tracks_count':0,
        'effective_settings':json_safe(effective),'changed_frames':[],'focus_frames':[],
        'legacy_candidate_loss_possible':True,'coordinates_scores_and_masks_preserved':True}
    previous_time=None;previous_index=None
    recent=deque(maxlen=12)
    with source_frames.open(encoding='utf-8') as read, partial.open('w',encoding='utf-8') as write:
        for line in read:
            row=json.loads(line)
            stamp=row['timestamp_ns'];index=row['frame_index']
            if isinstance(stamp,bool) or not isinstance(stamp,int):
                raise ValueError('Native timestamp_ns must remain an exact integer')
            if previous_time is not None and (stamp<=previous_time or index<=previous_index):
                raise ValueError('Replay requires strictly increasing native timestamps/frame indices')
            if list(row.get('resolution', resolution))!=resolution:
                raise ValueError('Replay frame dimensions changed')
            previous_time,previous_index=stamp,index
            candidates,originals=reconstruct_candidates(row)
            assigned=tracker.assign(candidates, selected_hands=selected, resolution=resolution,
                timestamp_ns=stamp, domain_mask=domain)
            hands,changes=preserve_observations(assigned, originals, selected)
            diagnostics=json_safe(deepcopy(getattr(tracker,'last_diagnostics',{})))
            output=deepcopy(row)
            output['hands']=json_safe(hands)
            output['identity_replay']={'operation':'Offline association of retained legacy SDK candidates; no model inference',
                'legacy_candidate_loss_possible':True,'assignments':changes,'tracker_diagnostics':diagnostics}
            write.write(json.dumps(output,allow_nan=False,separators=(',',':'))+'\n')
            statistics['frames']+=1
            statistics['retained_legacy_candidates']+=len(candidates)
            statistics['assigned_candidates']+=len(changes)
            statistics['dropped_retained_candidates']+=len(candidates)-len(changes)
            changed=sum(c['changed_original_slot'] for c in changes)
            statistics['changed_original_slot_count']+=changed
            statistics['assigned_sdk_label_disagreement_count']+=sum(c['disagrees_with_sdk_label']for c in changes)
            statistics['frames_with_ambiguity_diagnostic']+=int(_contains_reason(diagnostics,'ambig'))
            statistics['initialization_diagnostic_frames']+=int(_contains_reason(changes,'init')or _contains_reason(changes,'bootstrap')
                or bool(diagnostics.get('initialized_tracks'))or bool(diagnostics.get('reinitialized_tracks')))
            for field in ('initialized_tracks','reinitialized_tracks','expired_tracks'):
                events=diagnostics.get(field,[])
                statistics[field+'_count']+=len(events)if isinstance(events,(list,dict,tuple))else int(events or 0)
            brief={'frame_index':index,'timestamp_ns':stamp,'assignments':changes,'tracker_diagnostics':diagnostics,
                'candidate_wrist_normalized':[{'source_candidate_id':c['source_candidate_id'],
                    'sdk_label':c.get('handedness_label'),'xy':deepcopy(c['normalized_landmarks'][0][:2])}for c in candidates]}
            if changed:statistics['changed_frames'].append(brief)
            focus=(253,1933)if camera!='m03'else(126,966)
            if index in focus:statistics['focus_frames'].append({**brief,'preceding_12_native_frames':deepcopy(list(recent))})
            recent.append(brief)
            if max_frames is not None and statistics['frames']>=max_frames:break
    if not statistics['frames']:
        raise ValueError('Source observations are empty')
    if max_frames is None and statistics['frames']!=source['frame_count']:
        raise ValueError('Legacy manifest frame_count disagrees with the streamed observations')
    partial.replace(final)
    identity_path=ROOT/'src/ego_hand_pipeline/hand_identity.py'
    derived=deepcopy(source)
    derived.update(frames_path=str(final.resolve()),frame_count=statistics['frames'],
        frames_sha256=file_sha256(final),legacy_candidate_loss_possible=True,
        identity_replay={'operation':'offline_identity_reassociation_of_retained_legacy_candidates',
            'sdk_inference_run':False,'legacy_candidate_loss_possible':True,
            'lost_candidate_explanation':'Original extractor may have discarded a second same-label candidate; this replay cannot recover it.',
            'original_frames_path':str(source_frames),'original_frames_sha256':file_sha256(source_frames),
            'original_input_signature':deepcopy(source.get('input_signature')),
            'original_sdk_provenance':deepcopy(source.get('provenance')),
            'settings':settings,'effective_settings':json_safe(effective),'script_sha256':file_sha256(__file__),
            'identity_tracker_sha256':file_sha256(identity_path)if identity_path.is_file()else None,
            'coordinates_scores_and_masks_preserved':True,'timestamp_ns_preserved_exactly':True,
            'prediction_or_coordinate_fill':False,'truncated_by_replay_limit':max_frames is not None})
    derived['hand_identity_policy']='Temporal identity association of retained original SDK observations; original SDK labels preserved as classification diagnostics; no coordinate prediction/fill.'
    if max_frames is not None:
        derived['last_timestamp_ns']=previous_time
    manifest_path.write_text(json.dumps(json_safe(derived),indent=2,allow_nan=False),encoding='utf-8')
    (target/'statistics.json').write_text(json.dumps(json_safe(statistics),indent=2,allow_nan=False),encoding='utf-8')
    LOG.info('%s replay complete: %dframes, %dretained, %dassigned, %dside changes',
        camera,statistics['frames'],statistics['retained_legacy_candidates'],statistics['assigned_candidates'],statistics['changed_original_slot_count'])
    return derived,statistics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'.cache/identity_replay/ego02')
    parser.add_argument('--settings',type=Path,help='JSON identity settings, or a pipeline JSON with tracking settings')
    parser.add_argument('--max-frames',type=int)
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(message)s')
    if args.max_frames is not None and args.max_frames<1:parser.error('--max-frames must be positive')
    sources=json.loads((args.cache/'camera_manifests.json').read_text(encoding='utf-8'))
    settings={}
    if args.settings:
        settings=json.loads(args.settings.read_text(encoding='utf-8'))
        settings=settings.get('tracking',settings)
    manifests=[];statistics=[]
    for source in sources:
        derived,counts=replay_camera(source,args.output,settings,max_frames=args.max_frames)
        manifests.append(derived);statistics.append(counts)
    (args.output/'camera_manifests.json').write_text(json.dumps(json_safe(manifests),indent=2,allow_nan=False),encoding='utf-8')
    summary={'original_cache':str(args.cache.resolve()),'sdk_inference_run':False,
        'original_cache_or_output_modified':False,'legacy_candidate_loss_possible':True,
        'settings':settings,'cameras':statistics,'derived_camera_manifests':str((args.output/'camera_manifests.json').resolve())}
    (args.output/'summary.json').write_text(json.dumps(json_safe(summary),indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    main()
