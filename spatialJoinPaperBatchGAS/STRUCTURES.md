# 数据结构速查（spatialJoinPaperBatchGAS）

读代码时忘了某个结构长什么样，就来这里查。字段说明都对照过代码（2026-11-07）。
在 VS Code 里用 Ctrl+Shift+V 打开预览，或者右键 "Open Preview to the Side" 和代码并排看。

---

## 0. 五种编号（最容易混的地方）

| 编号 | 范围 | 含义 | 分配方式 | 删除时 |
|---|---|---|---|---|
| **对象 id** `obj` | 每侧各自从 0 开始 | 一个输入模型 | build：排序后的文件顺序；insert：`numObjectIds()` | 不复用，留空位 |
| **unit id** `u` | 每侧各自从 0 开始 | 小对象 = 1 个 unit；大对象切成多个 piece | build：按对象顺序；insert：追加到末尾 | 不复用，边区间置 {0,0} |
| **batch id** `b` | 每侧，= grouper leaf 下标 = IAS instanceId | 一组 unit，一个 GAS | build：bulkLoad；insert：追加或分裂 | swap-with-last，**会变** |
| **slot** `k` | batch 内，0..M-1 | batch 里第 k 个 unit = GAS 第 k 个 build input = `optixGetSbtGASIndex()` | 按 `leaf.objectIndices` 的顺序 | leaf 变了就重建 GAS |
| **edge id** `e` | 每侧边缓冲的下标 | 一条去重后的边 = 一条射线 | 按对象、再按 unit 连续存放 | 左移压缩，**后面的都会变** |

互相换算：

```
unit  → 对象     s.units[u].objectId
对象  → unit     s.objectUnits[obj]                 （空 = 已删除）
batch → unit     s.grouper.leaves[b].objectIndices  （名字叫 objectIndices，存的是 unit id）
(batch, slot) → 对象   flatBatchObjectIds[batchOffset[b] + k]   （any-hit 用）
对象  → 边       s.objEdgeRange[obj]  = [begin, end)
unit  → 边       s.unitEdgeRange[u]   = [begin, end)
边    → 对象     edgeToMeshIdBuffer[e]
```

层次：

```
对象 obj ──切分──▶ unit u（1 个或多个）──分组──▶ batch b（≤K 个 unit）──▶ 1 个 GAS ──▶ IAS（instanceId = b）
                       │
                       └── 边：每个 unit 的边在边缓冲里连续，每个对象的边也连续
```

---

## 1. 输入

### TriangleMesh — [renderer/SpatialJoinRenderer2.h](renderer/SpatialJoinRenderer2.h)
```cpp
std::vector<vec3f> vertex;   // 顶点坐标
std::vector<vec3i> index;    // 三角形 = 三个顶点下标（对象内局部编号）
int group = -1;              // 分组（RTSJ_GROUP_BY_PREFIX），默认不分组
```

### AABB — [grouping/SpatialGrouper.h](grouping/SpatialGrouper.h)
```cpp
float minC[3], maxC[3];      // 默认是"空盒子"：min = +max, max = -max，和任何东西都不相交
```
`valid()`、`expand(b)`、`surfaceArea()`。BoxBVH 的 remove 就是把盒子设回这个默认值。

---

## 2. 切分 — [partition/partition.h](partition/partition.h)

### Unit
```cpp
int    objectId;   // 属于哪个对象
size_t triBegin;   // 在这个对象的 GAS index buffer（pieceOrderedIndex[obj] 或原 index）里的第一个三角形
size_t triCount;   // 三角形数
AABB   box;        // 包围盒
```

### PartitionResult（build 时）
```cpp
std::vector<Unit> units;                          // 所有 unit，按对象顺序 → 下标就是 unit id
std::vector<std::vector<vec3i>> pieceOrderedIndex;  // 每个对象：重排后的三角形，每个 unit 连续；没切分的为空
int numPartitioned; double seconds;
```
上传成 GAS index buffer 并提取完边以后就释放了。

---

## 3. 一侧的全部状态：JoinSide — [renderer/JoinSide.h](renderer/JoinSide.h)

`SpatialJoinRenderer` 里有 `sideA`、`sideB` 两个；`side(Set::A / Set::B)` 取出。

| 分组 | 字段 | 按什么索引 | 说明 |
|---|---|---|---|
| 基本 | `isB`, `built`, `numLive`, `names` | | `numObjectIds()` = `vertexBuffers.size()`（含已删除） |
| **GAS 输入** | `vertexBuffers`, `indexBuffers` | 对象 id | 每个对象一块；删除时 free，位置保留 |
| **射线侧缓冲** | `mergedVertexBuffer` | 全局顶点号 | 所有对象的顶点拼接；**从不压缩** |
| | `mergedIndexBuffer`, `triangleToMeshIdBuffer` | 全局三角形号 | **死代码**（设备端不读，待办 3） |
| | `edgeIndexBuffer` (vec2i), `edgeToMeshIdBuffer` | edge id | 一条边一条射线；删除时左移压缩 |
| | `mergedVertexCapacity`, `mergedTriangleCapacity`, `edgeCapacity` | | 实际分配的元素数，insert 按 1.25 倍增长 |
| | `objTriangleRange`, `objEdgeRange` | 对象 id | [begin, end)；删除时置 {0,0}，后面的前移 |
| **unit** | `units`, `unitBoxes`, `unitTriangles` | unit id | |
| | `objectUnits` | 对象 id | 对象的 unit 列表；**空 = 已删除** |
| | `objectGroup` | 对象 id | 分组 |
| **batch** | `grouper` (SpatialGrouper) | | `grouper.leaves[b]` 就是 batch b |
| | `gasBuffers`, `traversables` | batch id | 和 leaves 一一对齐（swap-with-last 要同步搬） |
| | `ias`, `iasBuffer` | | |
| | `batchOffsetBuffer`, `flatBatchObjectIdsBuffer` | batch id / 扁平 slot | any-hit 查对象 id 的 CSR 表，每次更新全量重建 |
| **容量** | `sbtCapacity` | | 双重角色：环境变量的固定 K / SBT 记录数的历史最大值 |
| | `capacityFromEnv`, `autoCapacity` | | 是否用了 RTSJ_BATCH_CAPACITY；是否自动 K\* |
| | `ownedCapacity`, `ownedCapacityFromEnv` | | 大对象 owned batch 的 K（insert 时沿用） |
| | `expectedUpdates` | | RTSJ_EXPECTED_UPDATES |
| | `rebuildBytesPerTriangle` | | insert 显存上限用 |
| **cull** | `unitEdgeRange` | unit id | 每个 unit 的边区间；删除时置 {0,0} 或前移 |
| | `cullBvh` (BoxBVH) | | CPU 上这一侧所有 unit 盒子的树 |
| | `gpuCull` (GpuCullSide) | | GPU 副本 + 每次查询的输出 |
| | `cullValid` | | false = unit 和边对不上，不能 cull |
| | `cullDirty` | | true = 下次 cull 查询前要全量重建 |
| | `cullPending`, `cullUpdate`, `cullFirstNewUnit` | | 增量改动，等下次查询时 syncCull |
| | `partitioned` | | 有任何切分过的对象（cull 的前提之一） |
| touch | `touchIndex`, `touchIndexValid` | | 默认关闭 |
| insert 交接 | `pendingInserts` | 对象 id → PendingInsert | appendObjects 存，stageObject 取 |

### JoinSide::PendingInsert
```cpp
int objId;
std::vector<Unit> units;
std::vector<vec3i> pieceOrderedIndex;
std::vector<std::pair<size_t,size_t>> unitEdgeRange;   // 只有 append 阶段能算出来
double partitionSeconds;
```

---

## 4. 分组 — [grouping/SpatialGrouper.h](grouping/SpatialGrouper.h)

### SpatialGrouper
```cpp
std::vector<Leaf> leaves;              // = 所有 batch
int leafCapacity;                      // K：每个 leaf 最多几个 unit
long long leafTriangleCapacity;        // 每个 leaf 最多几个三角形（insert 显存上限写在这里）
```
主要方法：`bulkLoad`、`adoptLeaves`、`insert`（chooseLeaf + 必要时分裂）、`remove`、`dropOwnedLeaf`。

### SpatialGrouper::Leaf
```cpp
AABB bbox;
std::vector<int> objectIndices;   // ⚠ 存的是 unit id；顺序 = slot 顺序 = GAS build input 顺序
long long triangleCount;
int owner = -1;                   // ≥0：只装这个大对象的 piece（owned）；-1：shared
int group = -1;
```

### SpatialGrouper::RemoveResult
```cpp
std::vector<int> changed;   // 要重建 GAS 的 leaf（搬动之前的下标）
std::vector<int> removed;   // 被删掉的 leaf
int movedFrom, movedTo;     // swap-with-last：原来的最后一个 leaf 搬到了哪里
```

---

## 5. cull

### BoxBVH（CPU）— [cull/cull.h](cull/cull.h)
```cpp
std::vector<Node> nodes;   // Node { AABB box; int left, right; int first, count; }   叶子 left = -1
std::vector<AABB> items;   // 叶子里的盒子（每个叶子 ≤4 个），按节点顺序
std::vector<int> itemId;   // items[i] 是哪个 unit
std::vector<int> idItem;   // unit 在 items 里的位置（-1 = 不在树里）
int maxDepth; size_t removedItems;
```
- `insert` / `remove` 会把改过的下标记进 `Update { nodes, items }`
- `remove` 只把盒子置空，祖先不缩小
- `needsRebuild()`：深度 > 48 或删掉过半

### GpuCullSide（GPU）— [cull/cull_gpu.h](cull/cull_gpu.h)
```
① 这一侧的树（给对面查）：  nodes, items, numNodes
② 这一侧每个 unit（去查对面）：boxes, begin, count            ← 下标 = unit id
③ 每次查询的中间量：       traced, keptFlag, fullPrefix, pos
   输出（紧凑表）：         prefix  → devPrefix(),  compactBegin → devBegin()
容量：nodeCap, itemCap, unitCap = n + n/2 + 1024（留余量给增量更新）
```
`cull(other, keptUnits)`：用我的 unit 盒子查对面的树，返回要发的射线数。

---

## 6. 设备端参数：LaunchParams — [device/LaunchParams2.h](device/LaunchParams2.h)

后缀 **1 = A 侧，2 = B 侧**（结果对 = (A id, B id)）。每侧一套：

| 字段 | 来自 JoinSide | 用途 |
|---|---|---|
| `traversable1` | `ias` | 对面的射线打这个 |
| `vertexBuffer1` | `mergedVertexBuffer` | 射线端点 |
| `edgeIndexBuffer1`, `edgeToMeshId1`, `numUniqueEdges1` | 边缓冲 | 射线 + 所属对象；cull 时 num = 保留的边数 |
| `batchOffset1`, `flatBatchObjectIds1` | flat 表 | any-hit 查被命中的对象 |
| `cullPrefix1`, `cullBegin1`, `cullUnits1` | `gpuCull` 的输出 | 非空时射线号要先经过 `culledEdgeId` 换算成 edge id |
| `indexBuffer1`, `triangleToMeshId1`, `numTriangles1` | 死链 | 设备端不读 |

共用：
```cpp
hashTable, hashTableSize        // 结果去重哈希表（Pierce 的做法），2 的幂
compactResults, compactCount, compactCapacity   // 抢到空槽的线程顺便追加
dimension_x                     // launch 线程数（launchDim，raygen 按这个步长循环）
rayGenMode                      // 0 = 两个方向一次 launch；1 / 2 = 只发一侧
```

---

## 7. 其他小结构

| 结构 | 位置 | 内容 |
|---|---|---|
| `CUDABuffer` | [util/CUDABuffer.h](util/CUDABuffer.h) | `d_ptr`、`sizeInBytes`（字节）、`size`（元素数，部分代码手动维护）；alloc 用 cudaMallocAsync |
| `BuildTimes` | [renderer/SpatialJoinRenderer2.h](renderer/SpatialJoinRenderer2.h) | partition, upload, merge, edgeDedup, touch, accelBuild, ias, cullIndex, total |
| `StagedInsert` | 同上 | partitionSeconds, numUnits, newBatches |
| `Set` | 同上 | `enum class Set { A, B }` |
