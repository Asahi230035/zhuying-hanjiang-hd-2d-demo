# 竹影寒江录 · Zhuying Hanjiang

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![pygame-ce](https://img.shields.io/badge/pygame--ce-2.5.6%2B-2E8B57)](https://pyga.me/)
[![OpenGL](https://img.shields.io/badge/OpenGL-4.1%20Core%20(Native)-5586A4?logo=opengl&logoColor=white)](https://www.khronos.org/opengl/)
[![License: MIT](https://img.shields.io/badge/License-MIT-D4AF37.svg)](LICENSE)

> 一款基于 **Python + pygame-ce + 原生 OpenGL 4.1 Core (PyOpenGL + GLSL 410)** 从零构建的 **HD-2D 武侠战棋 RPG DEMO**。  
> *An HD-2D Wuxia Tactical RPG built from scratch with Python, pygame-ce, and native OpenGL 4.1 Core — featuring deferred/forward hybrid rendering, 4-bounce voxel GI, 6-slot point shadows, glTF 2.0 3D landmarks, volumetric relief characters, and HDR ink-and-sword-qi VFX.*

少年剑客萧砚携师父遗信行至栖霞寺，循着二十年前断桥救童的旧事，历经**听竹栖霞**（开阔翡翠湖面、栖霞寺与雨院铜钟）、**芦汀旧渡**（宽阔江湾渡口、樱庭与夜市灯火）、**五柳客舍·堂内**（暖烛木构客舍与旧渡官案）与**雁回残月**（深谷悬桥、侧谷哨棚与月夜寒潭古剑台），在烟雨渡口、暖烛客舍与孤峰剑台之间，追寻当年的摆渡人与背刀人。

![竹影寒江录标题画面](screenshots/01_title.jpg)

---

## 实机展示

| 芦汀旧渡 3D 夜市灯火 · `F3` 原生 OpenGL 4.1 管线观测 HUD | 雁回残月 · 3D 月夜寒潭与剑碑古剑台 |
| :---: | :---: |
| ![3D夜市与管线观测HUD](screenshots/02_street_gl_hud.jpg) | ![雁回残月寒潭](screenshots/06_vfx_ultimate.jpg) |
| **五柳客舍·堂内 · Blender 3D 木构室内与暖烛明暗** | **听竹栖霞 · Blender 3D 湖心亭、石拱桥与翡翠湖水倒影** |
| ![五柳客舍堂内](screenshots/03_indoor_inn.jpg) | ![听竹栖霞湖心亭](screenshots/04_hero_sprint_3d.jpg) |

---

## 核心特性

### 1. 原生 OpenGL 4.1 Core HD-2D 渲染引擎（无第三方高层框架）
- **极薄原生 PyOpenGL 4.1 后端（`zhuying/engine/gl_native.py`）**：直接封装 VAO/VBO/EBO、FBO、2D/Array/3D 纹理与 20 组 GLSL 410 Core 着色器程序，支持标量 Uniform 缓存、显存生命周期显式释放与 `--gl-debug` 完整调试模式。
- **画面参考《逸剑风云决》与《八方旅人》高对比明暗与全局光照**：
  - **按图自适应 3D 体素间接光（4 轮表面朝向反弹）**、方向光 PCSS 软阴影 + **6 槽局部点光 6 面体深度阴影**（`1536 × 1536` 静态深度缓存复用）；
  - 半分辨率噪声旋转双边滤波 SSAO、体积光束、平面水面反射、浅滩焦散与动态涟漪；
  - 分层圆盘 Bokeh 移轴景深、5 级 Dual Kawase Bloom、分场景日夜/室内 `16³` 3D LUT 调色与 ACES + 电影感 S 曲线 Tone Mapping（白日明暗比 `9.5–9.7×`，夜市 `26.4×`，月夜寒潭 `23.7×`，室内暖烛 `36.6×`）。
- **Blender 5.3 全场景 3D 资产库（34 个像素风 PBR `.glb`）**：
  - **30 个模块化 3D 古建/船只/地标/室内物件 `.glb`**（`lakepavilion`、`hall`、`inn`、`house`、`paifang`、`bridge`、`bellcourt`、`ropeshop`、`lookout`、`teahouse`、`moon_entry`、`ferry`、`foodstall`、`medicine`、`wall`、`crag`、`bankrocks`、`cargo`、`portload`、`stone_lantern`、`sword_stele`、`bronze_censer`、`bridge_post`、`teatable`、`archives`、`watchshed`、`kiln`、`herbshop`、`dye_rack`、`gardenbed`）；
  - **4 张逐图雕刻 3D 地形网格**（`map_0_terrain.glb`、`map_3_terrain.glb`、`map_4_terrain.glb`、`map_6_terrain.glb`），内嵌像素风 `BaseColor / Normal / Emissive` 贴图并自动合批，全面接入 PCSS 阴影、6 槽点光阴影、4 轮体素 GI 与平面水体倒影。
- **立体体积化主角移动 & 华丽 HDR 水墨剑气特效**：
  - 增强主角 3D 浮雕挤出深度、背面厚度壳体、动态轮廓光与双层接地接触阴影；配合步态弹性起伏、材质自适应 3D 踏地粒子（尘土/石屑/木屑/水花）与疾跑青墨残影；
  - 全新 GLSL 410 程序化 FBM 流动水墨剑气丝带、旋转八卦剑阵符纹、八芒星爆发闪光与 28 柄 3D 悬浮光剑坠落演出。

### 2. 浓缩高密度 3D 箱庭探索、潜行与心法战棋
- **3 张宽水景户外 3D 箱庭 + 1 间暖烛室内 + 江湖行旅大地图**：浓缩为听竹栖霞（`72×46`，`51.9%` 水面）、芦汀旧渡（`78×48`，`36.5%` 江湾）、五柳客舍·堂内（`22×16`）与雁回残月（`70×44`，`63.6%` 悬谷与月夜寒潭），完整保留全部剧情、3 门心法、10 招武学、8 项物证与 4 条差异化过关分支。
- **本地存档 / 读档与自动存档**：支持标题画面「继续江湖」、暂歇菜单手动存读档及过图/战后自动存档（JSON 持久化至 `~/.zhuying_hanjiang/`）。
- **三门心法与十招武学战棋**：《听竹诀》《寒潭映月功》《破岳剑意》随时按 `Q` 切换；十格招式含《破势剑》（击退撞墙破防打断）、《惊鸿刺》（穿身绕背必背击）与《万剑归宗》，配合侧击/背击、居高加成、野猪直线冲锋预警与哨探打断机制。
- **图形学管线观测 HUD（`F3`）**：实时展示原生 OpenGL 4.1 帧率、帧耗时、Draw Call、FBO/Shader 绑定次数、场景三角面数与 `F4` 延迟渲染通道切换（Final / Albedo / Normals / Depth / SSAO / Indirect GI）。

---

## 快速开始

### 环境要求
- **Python 3.11+**（推荐 Python 3.12）
- 支持 **OpenGL 4.1 Core** 的显卡驱动（macOS Apple Silicon / Intel 或 Windows 独显/核显）

### 从源码运行

```bash
git clone https://github.com/Asahi230035/zhuying-hanjiang-hd-2d.git
cd zhuying-hanjiang-hd-2d

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m zhuying
```

- **常用启动参数**：
  - `python -m zhuying --quality fast` — 流畅画质（适合核显）
  - `python -m zhuying --res 1920x1080 --fullscreen` — 1080p 全屏启动
  - `python -m zhuying --gl-debug` — 开启 PyOpenGL 逐调用错误检查

---

## 操作说明

| 场合 | 按键 / 操作 |
| :--- | :--- |
| **探索** | `WASD` / 方向键移动，`Shift` 快行，`E` 互动，`Q` 切换心法 |
| **地图 / 行旅** | `Tab` 本地地图与已查物证，`G` 江湖行旅大地图 |
| **对话** | `Enter` / `Space` / 鼠标左键推进 |
| **战棋战斗** | 鼠标或方向键选格，`Enter` / 左键确认，`1`–`0` 选招，`Q` 换心法，`Esc` / 右键取消 |
| **窗口与画质** | `F11` / `Alt+Enter` 全屏切换，`F9` 高/流畅画质，`V` 减弱动效，`M` 开关音乐，`F12` 截图 |
| **图形学观测** | `F3` 开关原生 OpenGL 管线观测 HUD，`F4` 轮切渲染通道，`F6` 间接光视图，`F7` 间接光开关，`F8` 阴影开关 |
| **存档与系统** | `Esc` 暂歇菜单（保存进度 / 读取存档 / 返回标题） |

---

## 实测性能（Apple M5 · 原生 OpenGL 4.1 Core · 全 3D `.glb` 场景）

1920×1080 高画质、关闭垂直同步、开启 6 槽点光阴影、自适应体素间接光、34 个 Blender PBR `.glb` 全 3D 建筑/地形与完整后处理（含完整 HUD 与 GPU 同步读回），冷启动首帧仅 **`1.03s`**：

| 场景 | 1080p 平均 FPS | 1080p 1% Low | p99 帧耗时 (ms) |
| :--- | ---: | ---: | ---: |
| 听竹栖霞（72×46） | 134.0 | 109.6 | 8.98 |
| 芦汀旧渡·北岸（78×48） | 133.4 | 102.5 | 9.42 |
| 五柳客舍·堂内（22×16） | 195.2 | 147.7 | 6.59 |
| 雁回残月（70×44） | 182.9 | 155.0 | 6.37 |
| 首领战 | 184.2 | 158.6 | 6.26 |
| 江湖行旅 | 133.8 | 125.4 | 7.90 |

---

## 架构文档与开源协议

- **核心技术架构与 3D 模型导入指南**：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **开源协议**：本项目采用 [MIT License](LICENSE) 开源。
