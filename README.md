# KittyDesk-Asset

KittyDesk 是面向 Windows 的桌面猫咪助手。点点在桌面上通过本地透明逐帧动画呈现。程序根据当前姿态、用户操作和桌面空间选择动作、切换朝向并控制位移。常规动画播放无需联网、调用生成模型或运行实时三维渲染器。

KittyDesk-Asset 负责角色参考、动画制作、抽帧、抠像、质量检查和打包。现有 v1.3.3 使用三维预渲染帧，新增动作计划以可灵（Kling）等工具生成视频，再离线处理为透明 PNG 序列和 pet.json。MP4 用于制作或预览，不能直接导入 KittyDesk。应用只接收符合约定的本地动画素材包。

| 仓库 | 负责什么 |
| --- | --- |
| [KittyDesk](https://github.com/shuaixia117/KittyDesk) | 加载、解码、缓存、透明窗口、动作调度、点击、拖动和提醒 |
| [KittyDesk-Asset](https://github.com/shuaixia117/KittyDesk-Asset)（这里） | 点点的渲染帧、参考图、动作清单、提示词，以及视频转素材和检查工具 |

两个仓库都是公开的。公开可读不代表里面的形象和图片可以任意再分发，仓库没有附带许可证。

| 左侧 | 正面 | 右侧 | 背面 |
|:---:|:---:|:---:|:---:|
| ![左侧](poses/left-rest.png) | ![正面](poses/front-rest.png) | ![右侧](poses/right-rest.png) | ![背面](poses/back-rest.png) |
| ![左侧站姿](poses/left-stand.png) | ![正面站姿](poses/front-stand.png) | ![右侧站姿](poses/right-stand.png) | ![背面站姿](poses/back-stand.png) |

[29 秒动画预览](examples/Diandian-Roam-v1.3.3.mp4) · [视频转素材](docs/video-to-pet.md) · [动作提示词](PROMPTS.md) · [开发说明](CLAUDE.md)

**现状**　能直接用的是 v1.3.3，874 张三维预渲染帧。视频转素材的离线流程已经跑通，验证用的是由现有透明帧合成的测试视频。真实的可灵视频做过一条 A01-慢眨眼，成品没有放进仓库，仓库里也没有可灵生成的动画。素材在 KittyDesk 的 Wine 环境里验证过，没有做过 Windows 真机验收。

## 还原素材包

需要 Python 3.10 或更高版本，在仓库根目录运行：

~~~bash
python tools/restore.py
~~~

只用标准库。它会校验分包、画布、清单引用和位移，生成 `baseline/`；已有同名目录时退出，不覆盖。在 KittyDesk 的 设置 > 动作与素材 里导入 `baseline/`。`packs/` 里的单个 ZIP 是存储分包，不能单独导入。

## 从视频做动作

另需 `ffmpeg` 和两个 Python 库：

~~~bash
python -m pip install -r requirements.txt
~~~

~~~bash
python tools/vid2pet demo build/demo
~~~

`demo` 用现有的正面眨眼合成一段带灰底的 1080p 视频，再抽帧、抠像、对齐、检查，最后放进四向包的副本。大约两分钟，不联网。`build/demo/import/pack` 可以直接导入 KittyDesk。换成自己的视频怎么做、每项检查的上限怎么来的、哪些背景抠不好，见[视频转素材](docs/video-to-pet.md)。

已经有对齐好的透明帧时，用 `python tools/blink.py 帧目录 新目录` 单独打包正面眨眼。

## 目录

- `views/` 四张外观参考，`poses/` 桌宠实际的起止姿态。正面的深色眼罩在画面左侧，不能用镜像代替转身。
- `packs/` 874 张透明帧的无损 ZIP 分包，`index.json` 存 SHA-256。`manifests/` 是可以直接审阅的清单。
- `pilot/` 转换配置，以及第一条试验用的灰底参考图和任务声明。写实新形象的动作按 `AXX-动作名称` 命名，如 `A01-慢眨眼.json`。任务声明默认 `dry_run`，费用上限 0。
- `tools/` 本地工具，`tests/` 测试，`docs/` 说明。
- `baseline/`、`runs/`、`build/` 不跟踪。原片、逐帧序列和日志放在这里，不提交。

素材包格式以 KittyDesk 的[素材规范](https://github.com/shuaixia117/KittyDesk/blob/main/docs/pet-assets.md)为准，这里不另写一份。

公开仓库不放真实相册、可识别的背景、账号、密钥、签名链接、私人备份和未审查的生成结果。
