# 参数与字段说明 · city-sky-title-intro

## 固定输出规格

- **画幅与分辨率**：`960 × 720`（4:3 横版）
- **帧率与时长**：`25 fps`，共 `84` 帧，`3.360` 秒
- **精确动态时序（V29）**：
  - 视频源读取偏置：`t + 0.08s`
  - `f0–7`：纯实景画面开场，建立空间与天空构图
  - `f8–12`：深红宽体粗黑无衬线城市大字与上方白色草写副题滑入，逐帧减速位移精确为 `70, 33, 12, 3, 0 px`，位移期间叠加 7 层低透明度残影拖尾
  - `f13–55`：大字稳居明亮天空层并被前景树影、桥梁、窗框或建筑自然遮挡，上方居中呈现精致白色草写副题与左右纤细十字准星
  - `f56–75`：城市名逐字母依次提亮为暖象牙白 `#fffaf5`（配微弱衬色光晕保障亮天清晰度）
  - `f76–83`：全字恢复深红 `#5b0709` 干净收尾
- **视频编码**：H.264（`libx264`）、`yuv420p`、`+faststart`、默认 `crf=18`
- **音频策略**：默认 `"reference"`（优先封装随包参考音轨或 `bgm_path`；传 `"original"` 可保留原视频音轨；无可用音轨或传 `"mute"` 时输出干净无声 MP4，不添加程序合成音效）
- **质检产物**：`<out>/work/qa_keyframes.png`（6 帧 2×3 联系表，仅内部质检，严禁对外发布）

## JSON 配置字段

| 字段 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `source` | `string` | 必填 | 用户城市/旅行视频（`.mp4/.mov/.mkv/.webm`）或照片（`.jpg/.png/.webp`）沙箱相对路径（兼容 `video`/`photo`/`photos[0]`） |
| `city` | `string` | `"SKYLINE"` | 巨幅深红宽体粗黑无衬线主标题（默认纯英文地名、街区或地标名，仅用户明确要求时支持中文兜底，兼容 `title` 或 `text[0]`） |
| `subtitle` | `string` | `"city horizon"` | 上方白色草写副标题（默认纯英文 2–4 个短词，仅用户明确要求时支持中文兜底，兼容 `text[1]`） |
| `sky_mask` | `string` | 自动分割 | 可选外部天空遮罩相对路径（白色为天空可见区）；省略时自动启用随包 `assets/sky_seg_model.npz` + 亮天暗景光度色度分离 |
| `subject_mask` | `string` | 无 | 可选外部前景遮挡物遮罩相对路径（白色为前景，脚本自动取反） |
| `title_y` / `title_y_ratio` | `number` | 自动定位 | 手动锁定标题垂直中心归一化坐标（`0.16–0.68`）；省略时自动扫描 `0.16–0.44` 选择最开阔天空带，并在遮挡率 > 28% 时自动上移并启用逐字可读性保护（确保每字 ≥ 78%–85% 清晰可读） |
| `title_color` | `string` | `"#5b0709"` | 主标题深红 HEX 颜色 |
| `active_color` | `string` | `"#fffaf5"` | `f56–75` 逐字点亮暖象牙白 HEX 颜色 |
| `subtitle_color` | `string` | `"#fffdf9"` | 上方草写副题与十字线 HEX 颜色 |
| `font_style` | `string` | `"bold"` | 均基于 `ArchivoBlack-Regular.ttf`：`"bold"`（默认 1.14× 宽体粗黑无衬线，还原原片建筑块状大字）或 `"compact"`（1.04× 略紧凑宽比） |
| `occlusion_strength` | `number` | `1.0` | 前景遮挡削减强度（`0.0–1.0`，`1.0` 为完全躲在前景之后） |
| `focus` | `[number, number]` | `[0.50, 0.45]` | 4:3 满幅裁切归一化焦点 `[fx, fy]` |
| `audio_mode` | `string` | `"reference"` | `"reference"` / `"original"`（保留视频原声）/ `"mute"`（静音） |
| `bgm_path` | `string` | 无 | 可选本地音频相对路径（自动对齐 3.360 秒封装 AAC 128k） |
| `crf` | `integer` | `18` | H.264 压缩质量（`14–28`） |

## stdout 返回结构

```json
{
  "status": "success",
  "artifact": {
    "relative_path": "outputs/final.mp4",
    "format": "mp4",
    "width": 960,
    "height": 720,
    "fps": 25,
    "frames": 84,
    "duration": 3.36,
    "audio": "mute"
  },
  "qa": {
    "keyframes_relative_path": "work/qa_keyframes.png",
    "sampled_frames": [2, 10, 28, 46, 64, 80]
  },
  "segmentation": {
    "mask_source": "bundled_sky_seg_model",
    "sky_coverage_ratio": 0.625,
    "title_y_norm": 0.34,
    "raw_occluded_fraction": 0.095,
    "effective_occluded_fraction": 0.095,
    "max_letter_occluded_fraction": 0.172
  },
  "checks": {
    "input_kind": "video",
    "city": "NEW YORK",
    "subtitle": "window skyline",
    "entry_frames": [8, 12],
    "highlight_frames": [56, 75],
    "glyph_coverage": "ok",
    "external_network_urls": 0
  },
  "visual_review": "not_performed"
}
```

## 常见错误码与处置

- `INVALID_JSON` / `INVALID_CONFIG`：检查 `--config-json` 是否合法且撇号已正确转义。
- `SOURCE_NOT_FOUND` / `MASK_NOT_FOUND` / `VIDEO_DECODE_FAILED`：核对素材或遮罩相对路径与可读性。
- `FFMPEG_MISSING` / `FFMPEG_ENCODE_FAILED`：环境缺少 `ffmpeg` 时立即停止并如实告知用户。
