---
name: city-sky-title-intro
description: 将用户上传的 1 段城市/旅行/海滨/街景短视频（推荐）或 1 张照片（单素材输入，不用于多图轮播）离线渲染为 4:3「城市名旅行片头」英文排版混合媒体特效短片（960×720、25fps、3.36 秒 H.264 MP4，默认纯英文画面文案）。采用顶部连通天空检测与亮天暗景分离（辅以随包 assets/sky_seg_model.npz 软校验）自动定位最开阔天空带并内置文字可读性保护，将深红巨幅宽体粗黑无衬线城市大字（#5b0709）与上方白色英文草写副题自然置入天空层，仅让建筑尖顶、桥梁、树叶或电塔等前景剪影自然掠过字前且保持每字 78%–85% 以上清晰可读；第 8–12 帧以 70/33/12/3/0 px 减速滑入配 7 层残影拖尾，第 56–75 帧逐字母点亮为暖象牙白（#fffaf5）。不用于多图轮播、静态海报或交互网页。
license: "MIT"
---

# 城市名旅行片头 · City Sky Title Intro

**看画面定真实城市/场景标题与副题 → 投放素材（可选遮罩）与完整 Skill 包至沙箱工作区 → 执行唯一固定脚本生成 MP4 → 私下审阅 6 帧联系表 → 仅发布唯一最终 MP4。**

**输入媒体类型说明**：仅支持单素材输入——**支持 1 段视频（推荐）或 1 张照片（不适用于多图轮播）**；**建议选用天空开阔、前景有建筑/桥梁/树叶/电塔剪影的画面**，遮挡层次与可读性最出片。

本 Skill 为端内固定脚本混合媒体特效包，100% 离线运行（仅依赖 Python 标准库、`Pillow`、`NumPy`、随包离线天空模型 `assets/sky_seg_model.npz` 与本地 `ffmpeg`，零联网、零额外装包），支持 `.mp4/.mov/.mkv/.webm` 视频（从 `t + 0.08s` 起读，短于 3.36 秒自动循环）与 `.jpg/.png/.webp` 照片（自动附加柔和推拉）双输入，输出 960×720、25fps、84 帧（3.36 秒）高清 H.264 `yuv420p` MP4。音频默认采用 `"reference"` 模式（优先封装随包参考音轨或本地 `bgm_path`；传 `"original"` 保留原视频音频；无可用音轨时输出干净无声 MP4，绝不合成怪异电子音效）。

---

## 执行流程

1. **查看上传素材并定制真实场景标题与副题（必做）**
   - 必填 **1 段视频（推荐）或 1 张照片**作为 `source`（单素材输入，不适用于多图轮播）；若仅安装 Skill 或未提供素材，先请用户上传天空开阔、前景含建筑/桥梁/树叶/电塔剪影的素材，不执行渲染。
   - **画面文字语言铁律**：画面内文字严格默认保持纯英文（与原片英文排版美学一致）：哪怕用户用中文发指令，画面里生成的全部文案也必须写自然、克制、贴合画面的英文，切勿自行写成中文以免违和；仅当用户明确要求「文字改成中文」或亲自给出指定中文词句时，才可使用中文。
   - **严禁照搬模板地名 `SHENZHEN`、严禁胡编画面里没有的天气/元素、严禁贴幼稚标签**：必须先查看上传画面中真实可见的城市风貌、建筑特征或旅行场景，拟定真实、克制、高级的英文 `city`（巨幅宽体粗黑无衬线主标题，建议 4–12 个大写英文字母）与 `subtitle`（上方白色草写副题，2–3 个英文短词）：
     - 晴朗/暮蓝天空与高压电塔剪影 → `city: "TOKYO"`, `subtitle: "blue twilight"`
     - 窗框俯瞰砖石摩天楼与开阔阴天 → `city: "NEW YORK"`, `subtitle: "window skyline"`
     - 跨海大桥或雪地路标与开阔天空 → `city: "SAPPORO"`, `subtitle: "winter trail"`
   - 若用户明确指定了城市名或副标题，严格原样填入 `city` 与 `subtitle`。详见[参数与字段说明](references/params.md)。

2. **投放素材（可选遮罩）与完整 Skill 包至沙箱工作区**
   - 可选提供 `sky_mask`（白色为天空）或 `subject_mask`（白色为前景，脚本自动取反）；省略时脚本自动结合顶部连通天空检测、亮天暗景分离与随包 `assets/sky_seg_model.npz` 软校验完成逐帧前景遮挡，自动扫描 `y ∈ [0.16H, 0.44H]` 锁定最开阔天空带，并启用**文字可读性保护**（确保每个字母至少 78%–85% 清晰可读，绝不被大面积窗框或楼宇吞没）。
   - 将用户视频/照片、可选遮罩/音频与本 Skill 完整目录（含 `scripts/render.py`、`assets/sky_seg_model.npz` 与 `assets/fonts/`）投放到**沙箱工作区**，后续仅使用真实相对路径，严禁传入外部 URL、绝对路径、`..` 或内部素材代号。

3. **执行唯一固定渲染命令**
   - 在沙箱工作区根目录直接执行唯一固定命令，所有参数通过 `--config-json` 一次直传：

```text
python3 '<包相对路径>/scripts/render.py' --out '<工作区内本次输出目录>' --config-json '{"source":"<素材相对路径>","city":"NEW YORK","subtitle":"window skyline"}'
```

   - **单引号转义规则**：Bash 外层使用单引号包裹路径与 JSON，JSON 内统一双引号；若文案含英文撇号 `'`，在 Shell 层必须转义为 `'\''`。
   - **硬性执行边界**：严禁现场编写或修改 Python/HTML/JS 脚本、严禁另写临时 `.json` 文件、严禁联网下载依赖或模型、严禁交付交互 HTML 页面或静态图代替唯一 MP4 视频。

4. **按 stdout JSON 状态推进与私下视觉验收**
   - 退出码 `0` 时，`stdout` 返回单个 JSON，包含 `artifact.relative_path`（`outputs/final.mp4`）、`qa.keyframes_relative_path`（`work/qa_keyframes.png` 6 帧 2×3 联系表）以及 `segmentation.sky_coverage_ratio` 与 `segmentation.title_y_norm`。
   - **私下质检与发布严格隔离**：先用宿主文件查看能力**仅私下读取** `qa.keyframes_relative_path` 验收，严禁将质检图发给用户。
   - **视觉验收门槛**：
     - `f2` 为干净无字实景开场，`f10` 清晰呈现深红大字滑入与 7 层柔和残影拖尾；
     - `f28`、`f46` 深红宽体粗黑无衬线城市大字稳居开阔天空带，前景电塔、树叶、桥梁或建筑尖顶仅轻巧自然掠过字前，**每个字母清晰可读面积达 78%–85% 以上**，均匀蓝天/晴空内绝无异常波浪挖空或整字被挡；
     - 上方白色草写副题与左右纤细十字准星清晰可读，未被上方暗色窗梁或画面顶部遮压；
     - `f64` 清晰呈现单个字母点亮为暖象牙白 `#fffaf5`，`f80` 恢复全字深红；编码符合 960×720、25fps、3.36 秒 H.264 `yuv420p` `+faststart`。
   - 若自动选位使副题靠近顶部遮挡物或需微调天空高度，全任务最多进行 **1 次**有明确依据的 JSON 修正（例如指定 `title_y` 或传入 `sky_mask`）并重跑同一命令，重新私下验收；退出码 `1` 时按 `error.remedy` 最多修正 1 次，严禁循环重试。

5. **仅发布唯一最终 MP4 并收尾**
   - 质检通过后，**仅发布唯一最终**视频成品 `artifact.relative_path`（`outputs/final.mp4`）。
   - 若宿主工具将**读取列表与发布列表分开**，务必将最终 MP4 相对路径同时原样填入两者，**严禁**将 `work/qa_keyframes.png` 混入发布列表。
   - 确认发布成功后用简洁自然的简体中文简短收尾，绝不暴露沙箱路径、错误码或脚本文件名。

---

## stdout 状态机与常见定制示例

| `status` | 退出码 | 关键返回字段 | 下一步动作 |
| :--- | :---: | :--- | :--- |
| `"success"` | `0` | `artifact.relative_path`、`qa.keyframes_relative_path`、`segmentation.title_y_norm` | 私下审阅 6 帧联系表并确认遮挡达标后，仅发布唯一最终 MP4。 |
| `"failed"` | `1` | `error.code`、`error.message`、`error.remedy` | 按提示做全任务最多 1 次有依据的 JSON 修正并重跑，不循环重试。 |

```text
# 1. 城市窗景视频片头（自动启用随包天空模型与亮天暗景前景遮挡）
python3 '<包相对路径>/scripts/render.py' --out 'outputs/city_intro' --config-json '{"source":"inputs/city.mp4","city":"NEW YORK","subtitle":"window skyline"}'

# 2. 紧凑粗黑宽比 + 手动天空高度或保留原视频音频
python3 '<包相对路径>/scripts/render.py' --out 'outputs/city_intro' --config-json '{"source":"inputs/harbor.mp4","city":"BAYSIDE","subtitle":"golden coast","font_style":"compact","title_y":0.38,"audio_mode":"original"}'
```

- **显式遮罩与离线模型双轨**：省略遮罩时默认由 `assets/sky_seg_model.npz` 与亮度/色度分离自动识别亮天与深蓝晴空并避让暗色树叶、窗框、电塔与楼宇；亦可传 `sky_mask` 或 `subject_mask` 精准接管。
- **字宽与色彩微调**：支持 `font_style: "bold" | "compact"`（基于 `ArchivoBlack-Regular.ttf`，默认 `"bold"` 呈现 1.14× 宽体建筑粗黑块感）以及自定义 `title_color`、`active_color`、`subtitle_color`，无需修改包内脚本。

---

## 随包资源

- `scripts/render.py`：离线天空遮挡分割、精确减速残影滑入、逐字点亮合成与 `ffmpeg` 编码固定脚本。
- `references/params.md`：完整 JSON 参数表、84 帧时序说明与错误码指南。
- `assets/sky_seg_model.npz`：轻量离线天空分割权重模型。
- `assets/fonts/ArchivoBlack-Regular.ttf`：深红宽体粗黑无衬线城市主标题字体（渲染时作 1.14× 宽体块状展开，匹配原片建筑感大字轮廓）。
- `assets/fonts/LaBelleAurore.ttf`：上方精致白色草写副标题字体。
- `assets/fonts/NotoSansSC-Bold.ttf`：仅在用户明确指定中文文案时的字形兜底。
- `assets/fonts/OFL.txt`：随包字体 SIL Open Font License 授权文本。

---

## 停止准则

- 修正达到 1 次上限后仍不满足视觉验收、环境缺少 `ffmpeg` 或发布受阻时，立即停止并如实告知用户，**绝不发布缺陷视频**。
