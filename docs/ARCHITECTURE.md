# 《竹影寒江录》核心技术架构文档

本文档描述重构后的 **`zhuying`（Python + pygame-ce + 原生 OpenGL 4.1 Core）** 引擎分层架构、渲染管线以及自定义 Blender `.glb` / `.obj` 3D 模型接入方式。

---

## 1. 分层包结构

```text
zhuying/
├── __main__.py           # 窗口管理（pygame-ce + OpenGL 4.1 Core）、HiDPI/全屏 F11、主循环
├── paths.py              # 资源目录、用户存档（~/.zhuying_hanjiang/）与截图路径
├── sound.py              # 三首场景 BGM 平滑淡入淡出 + 程序化合成音效 + 独立音量
├── engine/
│   ├── gl_native.py      # 极薄原生 PyOpenGL 4.1 封装（Shader/VAO/VBO/FBO/3D纹理/状态缓存/DrawCall统计）
│   ├── model3d.py        # 纯 Python + NumPy glTF 2.0 (.glb/.gltf) & .obj 加载器与内置 .glb 构建器
│   ├── renderer.py       # 延迟/前向混合 HD-2D 渲染管线（阴影、G-Buffer、光照、水体、HDR特效、后处理）
│   ├── camera.py         # 透视相机、探索前瞻、震屏、招式运镜与战棋射线拾取
│   ├── irradiance.py     # 按图自适应体素间接光（4 轮表面朝向反弹传播）
│   ├── local_shadows.py  # 6 槽 6 面体局部点光阴影与静态深度缓存复用
│   └── effects.py        # HDR 水墨剑气、3D 踏地粒子、残影、剑阵与多阶段招式演出
├── world/
│   ├── maps.py           # 3 张宽水景户外箱庭 + 1 处室内场景网格、锚点与遭遇配置
│   ├── geometry.py       # 连续平滑微起伏地形、立体崖岩、场景构建与 .glb 3D 物件放置
│   ├── scenery3d.py      # 程序化古建回退（飞檐翘角、瓦垄起伏、斗拱柱础、树根树冠）
│   └── region.py         # 江湖行旅立体山河大地图与路遇
├── gameplay/
│   ├── game.py           # 核心游戏状态机、八向身法与踏地物理、渡船、战棋调度
│   ├── story.py          # 对话系统、任务目标、世界空间 NPC 气泡与交互事件（StoryMixin）
│   ├── battle.py         # 战棋规则、三门心法、十招武学与敌方 AI
│   └── save.py           # JSON 存档/读档、自动存档与图形/音频设置持久化
└── ui/
    └── hud.py            # 漆木 HUD、存档/暂歇菜单、水墨招式条幅与 F3 原生 GL 管线观测 HUD
```

---

## 2. 原生 OpenGL 4.1 Core 渲染管线

整个渲染管线完全基于 **`PyOpenGL` (`OpenGL.GL`)** 直接调用 OpenGL 4.1 Core API，无第三方高层图形框架依赖：

```mermaid
flowchart LR
    A["1. 阴影通道<br/>方向光 1440² + 6槽点光 1536²"] --> B["2. 延迟几何 G-Buffer<br/>3D地形/古建/.glb + 立体浮雕角色"]
    B --> C["3. 间接光 & 屏幕空间<br/>自适应体素4反弹GI + 双边SSAO + 体积光束"]
    C --> D["4. 延迟光照 & 平面水体<br/>PCSS软阴影 + 24点光分块裁剪 + 水面反射焦散"]
    D --> E["5. 前向 HDR 特效<br/>FBM水墨剑气 + 3D飞剑 + 踏地粒子"]
    E --> F["6. 电影级后处理<br/>Bokeh移轴景深 + 5级Dual Kawase Bloom + 16³ 3D LUT + ACES"]
    F --> G["7. UI 合成呈现<br/>pygame-ce 零拷贝合成 + HiDPI 视口映射"]
```

### 关键性能优化设计
- **热路径关闭逐调用校验**：`gl_native.py` 默认关闭 `OpenGL.ERROR_CHECKING`（支持 `--gl-debug` 一键开启），并借助 `PyOpenGL-accelerate` 与标量 Uniform 缓存大幅削减 Python-C 边界调用开销。
- **静态点光深度缓存复用**：`local_shadows.py` 将静态几何与风吹柔体分离，静态点光阴影仅在光源槽位变化时重绘，并用 `GL_SCISSOR_TEST` 局部清空对应槽位。
- **显存生命周期管理**：`Renderer.release()` 显式释放全部 VAO、VBO、FBO、2D/Array/3D 纹理与 Shader Program。

---

## 3. 自定义 Blender / glTF 2.0 双轨 PBR 3D 模型接入指南

引擎通过 `zhuying/engine/model3d.py` 提供零外部重依赖的 **glTF 2.0 (`.glb` / `.gltf`)** 与 **Wavefront `.obj`** 双轨加载管线，同时支持：
- **内嵌 PBR 贴图轨**（`pbr_mesh.vert` / `pbr_mesh.frag`）：直接解析 Blender 导出的 BaseColor、Normal、Emissive 与 Roughness 贴图（像素风 Mipmap + `GL_NEAREST` + 8× 各向异性），并自动合批及接入方向光 PCSS 阴影、6 槽点光阴影、4 轮体素间接光与平面水体倒影；
- **引擎材质轨**（`mesh.vert` / `mesh.frag`）：支持 `extras.zhuying_material` 或 12-float 顶点格式，与程序化几何无缝融合。

### 替换内置 3D 古建 / 物件与地形
内置 34 个 Blender 5.3 `.glb` 资产位于 `zhuying/assets/models/`：
- **模块化古建与道具**（`<kind>.glb`，共 30 个）：如 `lakepavilion.glb`、`hall.glb`、`inn.glb`、`paifang.glb`、`ferry.glb`、`stone_lantern.glb`、`sword_stele.glb` 等，替换同名 `.glb` 即可自动覆盖对应 3D 模型（Y 轴朝上、1 单位 = 1 米）；
- **逐图雕刻 3D 地形**（`map_<地图编号>_terrain.glb`，共 4 张）：
  - `map_0_terrain.glb`：听竹栖霞（72×46）
  - `map_3_terrain.glb`：芦汀旧渡（78×48）
  - `map_4_terrain.glb`：雁回残月（70×44）
  - `map_6_terrain.glb`：五柳客舍·堂内（22×16）
- **可选整图附加模型**：放入 `map_<地图编号>.glb` 即可自动叠加到对应场景。
