# 检查并移除本机路径依赖

[English](path_portability.md)

公开代码和示例配置应使用参数、相对路径或环境变量，不应固定某个开发者的桌面、下载目录或其他仓库位置。
程序运行时通过 `Path.resolve()` 得到绝对路径，用于日志、缓存身份和来源核验，是正常行为；需要去掉的是写在源码和公开配置中的私人路径。

## 1. 搜索候选路径

在项目根目录运行以下命令。默认排除 Git 已忽略的模型、数据和运行目录，只查看准备维护的文本文件：

```powershell
# Windows 盘符路径，例如 C:\example 或 D:/example。
rg -n --glob '*.py' --glob '*.json' --glob '*.toml' --glob '*.md' '(?i)\b[A-Z]:[\\/]'

# Windows 用户目录、Linux /home 和 macOS /Users。
rg -n --glob '*.py' --glob '*.json' --glob '*.toml' --glob '*.md' '(?i)(?:[A-Z]:[\\/]Users[\\/][^\\/\s"<>]+|/(?:home|Users)/[^/\s"<>]+)'

# 兄弟仓库依赖、旧桌面路径和进程工作目录假设也需要人工检查。
rg -n --glob '*.py' --glob '*.json' --glob '*.toml' 'Desktop|Downloads|\.\./|Path\.cwd\(|os\.getcwd\('
```

这是候选搜索，不是自动修改规则。测试中的虚拟路径、文档示例和程序动态生成的路径可以合理存在。
不要用全局正则替换直接改业务代码：路径可能属于相机标定、缓存指纹或来源记录，改错会使程序读取另一份数据。
逐处确认用途，再修改参数来源并运行相关测试。

## 2. 用 argparse 和 pathlib 接收路径

下面是可保存为独立 Python 文件的完整示例。它约定：命令行相对路径以**启动时的工作目录**为基准；
JSON 配置里的相对路径以**配置文件所在目录**为基准。命令行参数覆盖配置。

```python
import argparse
import json
from pathlib import Path


def resolve_path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--input", dest="input_path")
    parser.add_argument("--output", dest="output_path")
    args = parser.parse_args()

    launch_dir = Path.cwd()
    config = {}
    config_dir = launch_dir
    if args.config is not None:
        config_path = resolve_path(str(args.config), launch_dir)
        if not config_path.is_file():
            parser.error(f"配置文件不存在：{config_path}")
        config = json.loads(config_path.read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict):
            parser.error("配置必须是 JSON 对象")
        config_dir = config_path.parent

    input_value = args.input_path or config.get("input")
    output_value = args.output_path or config.get("output", "outputs")
    if not isinstance(input_value, str) or not input_value.strip():
        parser.error("请通过 --input 或配置中的 input 指定输入")
    if not isinstance(output_value, str) or not output_value.strip():
        parser.error("output 必须是非空路径字符串")

    input_base = launch_dir if args.input_path is not None else config_dir
    output_base = launch_dir if args.output_path is not None else config_dir
    input_path = resolve_path(input_value, input_base)
    output_path = resolve_path(output_value, output_base)
    if not input_path.exists():
        parser.error(f"输入不存在：{input_path}")
    if output_path == input_path:
        parser.error("输出目录不能与输入相同")
    output_path.mkdir(parents=True, exist_ok=True)
    # 将 input_path、output_path 传给处理函数；不要在函数内部另设本机路径。


if __name__ == "__main__":
    main()
```

实际项目的配置规则应以对应说明为准，不要在重构时悄悄更改已有基准。
本项目的命令行路径和运行 JSON 中的普通路径以项目根目录为基准；
直接导入参数时，人员标定 JSON 中的相对 MANO 路径以该 JSON 所在目录为基准；可选照片适配器的资产路径目前以运行时工作目录为基准。详见[标定指南](calibration_zh.md)。更换基准时应同时更新文档和测试。

## 3. 忽略规则与已跟踪文件

`.gitignore` 只阻止未跟踪文件被自动加入，不会移除已经提交或暂存的文件。
修改规则后应检查实际索引，而不能只看磁盘目录：

```bash
git ls-files
git check-ignore -v --no-index data/example.mp4
git diff --cached --stat
```

确认某个数据文件不应继续跟踪时，可以仅从 Git 索引移除，保留本地文件：

```bash
git rm --cached -- path/to/private-video.mp4
git status --short
```

请将示例路径替换为已经核对的具体文件，不要对整个仓库执行批量取消跟踪。
`git rm --cached` 不会清除既有提交历史；如果历史中已有私人数据或密钥，需要另行处理历史及相关凭据。
文档中的精选展示素材可以通过明确的忽略例外保留，原始录制仍应排除。
