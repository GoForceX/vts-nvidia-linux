# VTS NVIDIA Linux

在 Linux 上使用 Steam VTube Studio 官方免费 NVIDIA Broadcast Tracker DLC 的原版 V2 面捕模型。原生 V4L2 采集实体摄像头，Wine 仅进行 NVIDIA 推理，通过 VTS Public API 驱动模型；免 SDK、NGC 与 OBS 虚拟摄像头。非官方项目。

需要 NVIDIA RTX、Linux NVIDIA 驱动、Wine 10+、FFmpeg、uv，以及 Steam 中已安装的 NVIDIA Broadcast Tracker DLC。

```bash
git clone https://github.com/GoForceX/vts-nvidia-linux.git
cd vts-nvidia-linux
uv run vts-nvidia-linux setup
uv run vts-nvidia-linux probe --smoke
uv run vts-nvidia-linux probe
uv run vts-nvidia-linux run
```

setup 自动下载并验证开源 CUDA/NVAPI 转接、DXVK、便携 Windows Python，只写独立 Wine prefix，不改 Steam/Proton。VTS 开启插件 API，关闭内置摄像头跟踪，并允许插件授权。

戴眼镜时可试去饱和、高光压缩、独立眼部姿态校准与联动：

```bash
uv run vts-nvidia-linux calibrate --kind pose-eyes --preprocess muted --filter 311
uv run vts-nvidia-linux run --preprocess muted --filter 311 --link-blinks right --flip-yaw
```

`--flip-yaw` 只修正水平转头；根据模型方向选择。联动会牺牲单眼 wink；`--link-blinks off` 恢复独立。不要误以为高光压缩能恢复完全被反光遮住的眼睛。其他参数与配置文件见英文 README。

`uv run vts-nvidia-linux doctor` 检查环境；`--dlc` 可指定非默认 Steam 库；`--device /dev/video0` 选择相机。日志在 data 目录的 logs 下。此前已在 RTX 4070 Laptop + Wine 11.23 的真实 Linux 电脑验证 V2 推理和 VTS 注入，其他环境及一键部署尚待实机确认。
