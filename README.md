<img src="docs/screenshots/DancePet.png" width="96" alt="DancePet">

# DancePet

把视频里的人物变成 Mac 桌面上的动态桌宠。拖入一段视频，DancePet 会在本机去掉背景，让人物在其他窗口上方静音循环播放。你可以拖动人物、调整大小，也可以开启鼠标穿透，直接操作人物下方的窗口。

**Apple 芯片 Mac · macOS 26 及以上 · 非商业测试版**

[下载发布版](https://github.com/wangdongovo/DancePet/releases/latest) · [本地编译](#本地编译) · [模型与许可](#许可)

## DancePet 1.10.0（构建号 26）

- 点击菜单栏图标即可打开控制面板，首次打开无需等待应用切换到前台。
- 右键菜单新增软件信息、手动检查更新和退出选项。
- 应用和菜单栏采用同款三叶镂空图标，菜单栏图标适配深浅模式。

## 下载与升级

在 [GitHub Releases](https://github.com/wangdongovo/DancePet/releases) 下载 `DancePet-1.10.0-arm64.zip`。解压后将 `DancePet.app` 移入“应用程序”文件夹。若发布包尚未生成，可在 [Actions](https://github.com/wangdongovo/DancePet/actions/workflows/package.yml) 查看构建进度，或[本地编译](#本地编译)。

升级前请等待视频处理完成并退出旧版。新版本沿用原有视频库和偏好设置，无需重新导入视频。

## 桌宠实拍

<p align="center">
  <img src="docs/screenshots/desktop.png" width="540" alt="DancePet 桌宠悬浮在代码编辑器上方，人物周围透出编辑器窗口">
</p>

## 抠像效果

| 原视频 | DancePet 桌宠播放预览 |
| :---: | :---: |
| <img src="docs/screenshots/original.png" width="270" alt="原视频中的人物和室内背景"> | <img src="docs/screenshots/result.png" width="270" alt="移除房间背景后的人物，裙摆底部渐隐"> |

两张图截自同一段视频的第 5.2 秒。右图用浅色背景衬托轮廓，实际播放时透明区域会露出桌面。人物身上的字幕已经嵌入原视频，抠像后仍会保留。

## 状态栏与更新

启动后，点击屏幕顶部的三叶图标即可打开面板，无需先切换到 DancePet。再次点击图标或在面板外点击可收起面板。菜单栏图标随系统切换深浅颜色。

右键点击图标或按住 Control 点击，可打开以下菜单。

| 菜单项 | 功能 |
| --- | --- |
| 关于 DancePet | 查看软件简介、版本号、构建号和 GitHub 项目主页 |
| 检查更新… | 比较本机版本与 GitHub 最新正式版。若找不到对应安装包，可直接查看发布页 |
| 退出 DancePet | 关闭应用并停止桌宠播放 |

仅在手动检查时访问 GitHub Releases。发现新版本后，点击“下载更新”用浏览器下载 Apple 芯片版 ZIP。完成正在处理的任务后退出 DancePet，解压并用新版替换原来的应用，再重新打开。视频库保存在应用包外。

## 从导入到播放

打开 `DancePet.app` 后，点击屏幕顶部菜单栏里的 DancePet 图标。应用常驻菜单栏，Dock 中没有常驻图标。

| 导入视频 | 本地抠像 |
| :---: | :---: |
| ![拖入视频或点击加号](docs/screenshots/import.png) | ![正在抠像，环形进度显示 3%](docs/screenshots/progress.png) |
| 拖入视频，或点加号选择文件。 | 收起面板后仍会继续处理，点 × 可取消。 |

处理完成后，桌宠会自动开始播放。再次点击菜单栏图标，拖动滑块调整大小，或从视频库切换作品。

- **移动与穿透**　直接拖动人物调整位置。点箭头图标开启鼠标穿透，再次点击即可恢复拖动。
- **控制播放**　点暂停键定格动作，点眼睛临时隐藏桌宠。点文件夹在访达中定位处理结果。
- **手动修正**　头饰或衣服缺失时，点铅笔，在原视频首帧选“保留”并点选缺失区域。背景残留可用“移除”标记。生成新版本后，旧结果仍可在视频库里切换。
- **离线处理**　应用内含模型与 ONNX Runtime，无需安装 Python、CUDA 或上传视频。首次处理会在本地编译 RVM，处理结束前请勿退出应用。

单人、轮廓清晰、主体完整入镜的视频效果较好。快速遮挡可能导致标记漂移。手动修正需要原视频，原文件移动后可重新选择。

处理结果保存在 `~/Library/Application Support/DancePet`。备份时请同时保留 MOV 和同名 `.mask` 文件。示例原片和个人视频库不随应用分发。

## 仓库里有什么

源码、图标、预转换模型和编译依赖都在仓库里，克隆后可以直接编译。已编译的 `DancePet.app` 不进仓库，由 `build.command` 或 GitHub Actions 生成。

- `DancePet.swift`、`Infer.cpp`、`Automatic.cpp`、`Polish.cpp`：界面、推理和细化
- `DancePet.icns`、`DancePetMenu*.png`：应用图标和菜单栏图标
- `build.command`：本地编译脚本
- `models/`：SAM 2.1 与 MaGGIe 的预转换权重
- `RVM.mlmodel`：RVM MobileNetV3 权重
- `onnxruntime-osx-arm64-1.23.2/`：macOS arm64 的 ONNX Runtime
- `Notices/`：第三方许可与模型说明
- `Conversion/`：重做 MaGGIe 转换的脚本，日常编译用不到

`models/maggie.onnx` 和 `models/vision_encoder.onnx_data` 超过 GitHub 单文件限制，用 Git LFS 存放。克隆前安装 [Git LFS](https://git-lfs.com/)：

```bash
brew install git-lfs
git lfs install
git clone https://github.com/wangdongovo/DancePet.git
```

## 本地编译

需要带 macOS 26 或更新 SDK 的 Apple 命令行工具。

```bash
zsh ./build.command
```

脚本用 `swiftc` 和 `clang++` 编出 `DancePet.app`，打上临时签名，并把模型、ONNX Runtime 和说明拷进包内。软件尚未使用 Developer ID 签名和公证，不能保证其他电脑上的 Gatekeeper 允许直接打开。请勿以已公证或获商业授权的版本发布。

## 提交规范

开发时使用 Node.js 24 和 npm。首次克隆后，在仓库根目录运行以下命令安装 commitlint 和本地提交钩子。单独编译应用无需 Node.js。

```bash
npm ci --ignore-scripts
npm run hooks
```

使用 `类型(可选范围): 简短说明`，标题最多 100 个字符。可用中文，冒号后留一个空格。

| 提交示例 | 适用情况 |
| --- | --- |
| `feat(player): 支持切换播放速度` | 新增功能 |
| `fix(matte): 减少发丝边缘闪烁` | 修复问题 |
| `docs: 更新导入说明` | 文档与截图 |
| `ci: 校验发布版本` | 自动化流程 |
| `chore(release): 发布 v1.10.0` | 发布准备 |

不兼容的变更在冒号前加 `!`，并在正文说明迁移方式。已有自定义钩子时，安装脚本会停止，请将 `scripts/commit-msg` 接入已有流程。GitHub 会对发往 main 的拉取请求和推送检查新增提交。

## 版本与自动打包

`package.json` 统一维护发布版本 `version` 和构建号 `buildNumber`。每次正式发布在当前版本基础上选择一次升级，修复或维护增加补丁号，兼容的新功能增加次版本号，不兼容变更增加主版本号。每次升级同时递增构建号，普通提交保持两个字段不变。

例如，从 1.10.0 准备下一个补丁版时运行以下命令，再提交两个清单文件和本次变更。

```bash
git fetch origin --tags
npm version patch --no-git-tag-version
npm pkg set buildNumber=27 --json
node scripts/check-version.cjs
```

推送到 `main` 或在 Actions 的 **Package** 中手动运行 main 分支，校验通过后默认用 `macos-26-intel` 交叉编译 arm64 应用。手动运行还可选择 `macos-26`。

- 每次成功打包都将 `DancePet-<版本号>-arm64.zip` 上传为 `DancePet-macos-arm64`，在 Actions 中保留 30 天。
- 只有版本高于已发布标签时才创建 [GitHub Release](https://github.com/wangdongovo/DancePet/releases)。同版本重跑保留原标签和附件。回退版本或构建号不匹配会中止打包。

## 处理方式

- SAM 2.1 Hiera Tiny 每 12 帧做一次提示分割。RVM 每帧提供初始人像和前景颜色。用户提示点用局部块匹配跟踪，未使用 SAM 官方视频记忆模块。
- MaGGIe 视频权重通过 ONNX 运行三帧窗口的稠密分支，每四帧更新。保留双向 ConvGRU，省略依赖 spconv CUDA 的稀疏细化头。原生 C++ 和 Swift 根据色彩、连通性和时间连续性细化。详见 `Notices/Models.txt`。
- 播放器改用双重覆盖率平滑与轮廓内侧颜色采样。原有视频库和标注保留。
- 导入时自适应检测头部边缘，过滤外侧低饱和残留，抑制静止区域的轮廓闪动。对旧素材重新导入即可使用。

## 许可

非商业测试版。RVM 权重为 GPLv3，全文见 `LICENSE`。MaGGIe 代码为 CC BY-NC 4.0，其视频权重为 CC BY 4.0。SAM 2.1 为 Apache 2.0。ONNX Runtime 见 `Notices/`。各模型来源与改编说明见 `Notices/Models.txt`。

重做 MaGGIe 转换需要额外的开发环境和原始权重，步骤见 `Conversion/README.md`。
