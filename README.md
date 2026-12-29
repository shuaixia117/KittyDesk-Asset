# KittyDesk Asset · 点点的动画工作室

点点的四向桌宠动画、姿态参考和 Kling 图生视频试验。桌面程序在 [KittyDesk](https://github.com/shuaixia117/KittyDesk)，这个仓库只负责动作制作与素材打包。

| 面向左侧 | 正面 | 面向右侧 | 背面 |
|:---:|:---:|:---:|:---:|
| ![左侧](poses/left-rest.png) | ![正面](poses/front-rest.png) | ![右侧](poses/right-rest.png) | ![背面](poses/back-rest.png) |
| ![左侧站姿](poses/left-stand.png) | ![正面站姿](poses/front-stand.png) | ![右侧站姿](poses/right-stand.png) | ![背面站姿](poses/back-stand.png) |

[看 29 秒动画预览](examples/Diandian-Roam-v1.3.3.mp4) · [动作提示词](PROMPTS.md) · [Claude Code 工作说明](CLAUDE.md)

当前基线为三维预渲染的 v1.3.3，兼容 KittyDesk 的 b77c302 版位移字段。示例视频由素材合成，尚未完成 Windows 真机验收。仓库没有已付费生成的 Kling 视频。

## 还原桌宠素材

在仓库根目录执行，建议使用 Python 3.10 或更高版本。

~~~bash
python tools/restore.py
~~~

脚本只用标准库，校验分包、画布、清单引用和位移，生成 baseline/。已有同名目录时会退出以保护修改。将包含根 pet.json 的 baseline 目录交给支持四方向的 KittyDesk。单个 ZIP 是存储分包，不能单独导入。

## 离线跑通眨眼试验

~~~bash
python -m pip install -r requirements.txt
python tools/blink.py demo build/demo
~~~

检查 build/demo/qa.json。Solo 是独立正面小样，front 是四向包中的正面组件。demo 使用旧版 13 帧，无网络调用。替换为已对齐的透明帧时执行以下命令，输出目录需全新。

~~~bash
python tools/blink.py runs/blink/aligned build/blink-v1
~~~

输入为 16 fps、416 × 288 的 RGBA PNG，从 0000.png 连续编号。脚本不做视频生成和抠像。务必在深浅背景检查眼罩、毛边和接缝，自动检测不能判断猫的神态。

## 目录与版本

- views/ 保存四张生成式外观参考，poses/ 对应桌宠实际端点。正面的深色眼罩在画面左侧，不能用镜像代替转身。
- packs/ 是 874 张透明帧的无损 ZIP 分包，index.json 存放 SHA-256。manifests/ 保存可直接审阅的 JSON。
- pilot/ 包含铺灰底的正面参考和本地任务描述。默认 dry_run，连接器需在本机单独配置。
- tools/ 为本地开发工具。baseline/、runs/、build/ 默认不跟踪。新动作先输出到独立目录，再审查和版本化，不直接覆盖基线。

当前程序支持四向起卧、八段相邻站姿转身及左右行走。运行时使用画布锚点 (208,264)、参考体高 160。start、walk、stop 每段位移分别是 100.575、107.28、113.985 画布像素。按每帧 forward 前进，stop.enter 定义中途停止的相位。更换步态时必须重新标定。

公开仓库不存放真实相册、账号、密钥、私人备份和未审查的生成结果。
