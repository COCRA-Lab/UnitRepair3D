# UnitRepair3D 阶段进展说明：从软件 ABI 到 3D 模型的“物理单位 ABI”

> 面向本科生合作者的半科普说明。目标不是让读者先学完整个 3D 重建领域，而是先建立几个直觉，再看懂我们这段时间到底做出了什么、为什么这些结果有意义，以及还差什么。

## 1. 先回忆一下：API 和 ABI 到底差在哪

你之前已经听过软件工程里的 API 和 ABI。这里先用最简单的话复习，因为我们现在的研究正好可以从这个概念自然延伸出去。

**API（Application Programming Interface）更像“你可以调用什么服务”。** 例如一个库告诉你有 `add(a,b)`、`load_image(path)` 这些函数；你知道函数名、参数和返回值，就知道在源代码层面怎样使用它。

**ABI（Application Binary Interface）更像“双方真正交接数据时，底层到底按什么规矩来”。** 比如参数放寄存器还是栈里、一个结构体的字段怎么排列、整数多大、谁负责清理栈、函数名在二进制里怎样编码等。两个程序即使源语言不同，只要遵守同一个 ABI，也可以合作。C/C++、Rust、Python 的原生扩展经常就是靠类似的二进制约定连接起来的。

可以把它类比成：

- API 是餐厅菜单：你知道“能点宫保鸡丁”。
- ABI 是后厨和传菜口的具体交接规则：盘子多大、编号怎么写、哪一边负责回收餐具。
- 又或者，API 是“这个插座能供电”，ABI 是插头形状、针脚位置、电压和频率。只知道“能供电”还不够；220V 设备直接接到不兼容的供电规范上，接口外形能插进去也可能出问题。

这个区别对我们现在的研究非常重要：**深度学习模型之间也存在“看起来能连上，但实际数值约定不一致”的情况。**

## 2. 3D 重建模型在干什么？先不用懂神经网络细节

我们研究的是“前馈式 3D 重建”。可以先把一个模型想成一条流水线：

1. 输入同一个场景的几张照片，以及相机在哪里、朝哪个方向看；
2. 模型根据这些信息猜出空间中的几何结构，例如每个像素离相机多远；
3. 再把几何变成某种 3D 表示。现在很多系统会预测大量“3D 高斯”，可以把它们想成空间里很多带颜色、大小和透明度的小云团；
4. 最后用渲染器从新的视角重新“拍”出图像。

关键点在于：流水线里并不是所有数字都只是抽象特征。有些数字带着很具体的物理含义。

例如：

- 相机平移：是一个长度；
- 深度：也是长度；
- 逆深度 / disparity：大致是“1 / 长度”；
- 高斯的大小：是长度；
- 协方差（可以粗略理解为高斯在三维空间中的尺度平方）：是“长度的平方”；
- RGB 颜色、透明度、旋转：通常不应该随“米换成厘米”而改变。

为了方便，我们用 `L^k` 记这种关系：

- `L^1`：长度，例如深度；
- `L^-1`：逆长度，例如 inverse depth / disparity；
- `L^2`：长度平方，例如某些协方差量；
- `L^0`：不随长度单位变化，例如 RGB。

## 3. “米”和“厘米”为什么会变成一种隐藏 ABI

设想一个真实物体离相机 2 米。我们也可以说它离相机 200 厘米。**物理世界完全没变，只是数字的表示方式变了。**

因此，如果我们把同一个场景从“米制数字”换成“厘米制数字”，一个物理上正确的系统应该满足：

- 深度数字扩大 100 倍；
- 逆深度缩小 100 倍；
- 长度平方扩大 10000 倍；
- RGB 图像基本不变。

问题是，真实的 3D 模型往往由很多组件拼出来：数据预处理、几何模块、神经网络、Gaussian head、渲染器、checkpoint 适配代码……它们之间通常只约定了 tensor 的 shape 和 dtype，例如“这里是 `[B, 37, H, W]` 的 float32”。

但 **shape 对得上，不代表物理含义的数值约定也对得上。**

最典型的例子就是：上游输出了数字 `100`，它心里想的是“100 厘米”；下游 frozen checkpoint 看到 `100`，却按照训练时的习惯把它当成“100 米”。从 PyTorch 看，这个 tensor 完全合法：尺寸正确、类型正确、程序不会 crash；但物理意义已经错了。

这和软件 ABI 很像：

> API 层面：双方都同意“这里传一个深度 tensor”。
> 物理 ABI 层面：双方还必须同意“这个 tensor 里的数字到底按哪种单位/尺度约定解释”。

所以我们把这种隐藏约定称作 **physical unit ABI（物理单位 ABI）**。它不是传统 CPU 二进制 ABI，但思想相同：**真正决定组件能否正确协作的，不只是接口名字和形状，还有运行时数值的表示约定。**

## 4. 一个很重要的转折：不能把论文写成“让模型具有单位等变性”

研究早期很容易产生一个听起来很自然的目标：

> “模型换了单位以后会出错，那我们把它修成 unit-equivariant 不就行了吗？”

但是我们后来发现，这个表述太弱，甚至有一个很强的简单 baseline。

如果整个模型的**外部输入和输出**是什么物理类型都已经知道，而且我们也知道“现在是米换厘米，比例是 100”，那么可以把整个模型当成黑箱：

1. 先把输入从当前单位换回 checkpoint 熟悉的单位；
2. 让原模型正常运行；
3. 再把输出换回当前单位。

这相当于给整个黑箱前后各加一个单位转换器。只要外层类型和比例都知道，这件事在数学上并不神秘。

因此，我们现在明确把它当成 **global baseline（全局基线）**，而不是论文的核心创新。

真正困难的问题是：

> **错误发生在内部某一个局部接口，而外面的其他东西都还是原来的单位时，怎么办？**

类比成工厂：整个工厂都按米工作时，在大门口做一次“厘米 -> 米”转换很容易；但如果只有 7 号传送带突然把“厘米数字”交给一台按“米数字”校准的旧机器，其他生产线都没变，那么把整个工厂所有数字统一乘 100 并不能普遍解决这个局部错误。

这就是我们现在真正研究的 **local / heterogeneous unit ABI mismatch（局部、异构的单位 ABI 不匹配）**。

## 5. 现在的系统可以理解成四个角色：侦察、判案、修复、链接

### 5.1 UnitTrace：像给流水线做“X 光”

我们把**同一个物理场景**用不同长度单位描述，例如 0.5 倍、2 倍、4 倍的数值表示，然后观察模型内部每个接口怎么变化。

如果某个量应该是 `L^1`，但它没有按比例变化，或者它进入某个 learned module 后第一次出现明显违反物理规律的行为，就说明这里可能是一个“单位泄漏点”。

注意：UnitTrace 看到的是**行为证据**，不是直接读懂了代码的语义。

### 5.2 Runtime candidate generator：像侦探先列嫌疑人

早期版本还有一个明显弱点：人要先告诉系统“你去看这几个模块/这几个 channel”。这会让审稿人问：那真正困难的定位是不是其实由人完成的？

因此我们增加了 runtime scanner。它不看 UnitRepair 的答案，而是观察很多模块输入/输出在单位变化下的响应，自动找到“这里大多数 channel 像 `L^0`，只有一两个 channel 很异常”的接口，再生成少量候选。

这里必须强调：**候选生成器只是侦探，不是法官。**

一个 channel 在实验里“看起来像 `L^2`”，不代表它语义上就一定是 `L^2`。后面的实验甚至专门证明了这一点。

### 5.3 Semantic certificate：像法官，不能只听一个证人的话

每个候选最终都要经过几个互相独立的检查：

1. **native identity**：在 checkpoint 原本熟悉的单位下，安装 repair 后必须和原模型完全一样；
2. **typed closure**：内部物理类型关系要能闭合；
3. **外部物理规律**：RGB 应该保持 `L^0`，depth / means 应按 `L^1`，covariance 应按 `L^2` 等。

只有一个候选同时通过所有检查，系统才接受；零个通过或者多个同时通过，都要 **fail closed**：宁可说“我不知道”，也不猜。

这很像刑事取证：监控录像、指纹和时间线要互相吻合，不能只凭“长得像”。

### 5.4 UnitRepair / ABI linker：像局部转接头，而不是改机器内部

确认某个接口的物理类型以后，UnitRepair 不修改 checkpoint 权重，也不重新训练网络，而是在那个局部接口前后自动插入正确的数值转换。

最简单的规则是：如果一个量是 `L^k`，源组件和目标组件使用的长度单位分别是 `u_s` 和 `u_t`，那么转换因子就是 `(u_s/u_t)^k`。

重要的是：在 checkpoint 的原生单位下，这个因子严格等于 1，所以 repair 不应该改变原模型。

我们后来又做了 multi-gauge / ABI linker：不同局部接口可以有**不同的单位比值**，不再假设整个模型只能有一个全局 scale。它更像一块有很多不同标准插口的转接面板。

## 6. 自动化能力是怎样一步一步长出来的

如果把这段时间的进展画成一个“自动化阶梯”，大概是这样：

### 第 0 级：人把接口和修复都写好

最弱，也最容易被质疑。系统只是验证人的答案。

### 第 1 级：人给几个候选，机器自动选

我们做过 semantic port selection 和 repair closure selection。机器会把错误候选淘汰，并且在没有唯一答案时拒绝选择。

### 第 2 级：机器自己生成 location 候选

现在已经在三种架构上做了 blind replication：DepthSplat、MVSplat 的 input channel，以及 F4Splat 的 structured output attribute。合计 **12/12** 搜索成功生成正确候选区域。

### 第 3 级：location 和物理类型一起猜，再由证书裁决

这是更关键的一步。不是先告诉机器“这是 `L^1`”，而是让它把候选 location 和 `{-2,-1,0,1,2}` 这些物理指数一起组合搜索。

- **F4Splat：4/4 held-out scenes，100 个 blind hypotheses。** 唯一恢复 `scales : L^1`。
- **DepthSplat：4/4，60 个 hypotheses。** 唯一恢复目标 input channel 为 `L^1`。

DepthSplat 有一个特别重要的现象：这个正确 channel 的**原始经验 scaling 最像 `L^2`，四个 scene 都是如此**；但真正的物理证书仍然唯一判断它是 `L^1`。

这直接说明：**“观察到怎么缩放”不等于“知道它是什么物理量”。** Runtime orbit 只是产生线索，semantic certificate 才负责定性。

### 第 4 级：输入位置、输出位置、物理类型和一个原子 closure 一起找

在 MVSplat 上，我们又把自动化向前推了一步。Runner 只知道一个比较宽的 `depth_predictor` 范围，不知道目标 input module、input channel、output module、output channel、`L^k`，也不读 `repair_group` 或 expected closure。

四个 task-held-out scenes 上总共完整评估 **120 个 hypotheses**，结果 **4/4 唯一恢复**：

- input：`refine_unet` 的 channel 35；
- output：`to_disparity` 的 channel 0；
- 两边共享 `L^-1`；
- 这两个边界应该组成一个原子的 residual repair closure。

更有意思的是，一个“错误 output channel”在四个 scene 上都能通过内部 typed closure，却会被 RGB/depth/means/covariance 的外部物理规律拒绝。

这说明第二件事：**“内部类型自洽”也不等于“语义正确”。**

综合 F4Splat、DepthSplat 和 MVSplat，目前 joint synthesis 的 prospective 证据是 **12/12 scenes、3 个架构、3 种接口形态、280 个 blind hypotheses**。

### 第 5 级：repair closure 不再靠人枚举——CEGIS

还有一个问题：即使每个物理接口都定型了，哪些接口必须一起 repair？早期我们会让程序枚举一小组人工给出的组合。

现在用了类似 **CEGIS（counterexample-guided inductive synthesis）** 的思路。可以把它理解成维修工：

1. 先不装 learned repair；
2. 跑一次检查，找到最早出现的 typed counterexample；
3. 把这个失败点和它附近必要的物理输入一起括起来，作为一个原子修复块；
4. 再跑；
5. 如果又出现新的 counterexample，再扩展；
6. 直到所有检查通过，或者无法唯一继续时失败退出。

在 prospectively frozen 的 DepthSplat/MVSplat 实验中，**8/8** held-out runs 都自动闭合，而且 runner 不读取 `repair_group`、expected closure，也不暴力枚举全部子集。

### 第 6 级：从“整个模型”里先找哪一片值得查

这是我们现在正在继续推进的方向。之前即使 MVSplat 已经能自动找 input/output/type/closure，人仍然先告诉了系统一个比较宽的 `depth_predictor` 范围。

新的 whole-model boundary ranking 不看模块名，而是在整个运行图里寻找“多数 channel 行为一致、少数 channel 明显不同”的物理边界信号。

开发实验里：

- DepthSplat 一次 full runtime scan 有 558 个模块，真正关键的 `gaussian_regressor` 被排到 rank 1；
- MVSplat 有 459 个模块，目标 `refine_unet` 排到 rank 10，因此我们不把 ranking 当成“神谕”，而把它当 top-K proposal，再交给后面的严格证书。

随后我们把这一步做成了真正的 prospective 实验：先公开提交 protocol / runner / expected-result prereg，再对 4 个此前没有被任何 targeted diagnostic/search 使用过的 task-held-out scene 做推理。结果 **4/4 全部通过**。每个 scene 都从整个 DepthSplat runtime 图开始扫描，目标 `gaussian_regressor` 在 frozen top-5 规则下实际上都是 **rank 1**；程序随后从前五个候选模块自动生成局部 channel 候选，共得到 14 个 location，再和 5 个 `L^k` 指数交叉，所以每场完整评估 **70 个 hypotheses**，四场合计 **280 个**。四场都唯一恢复 `gaussian_regressor / arg0 / ch3 / L^1`，所有候选在 native unit 下保持 exact identity，错误候选全部被证书拒绝。

这一步的意义不是“whole-program semantic inference 已经解决”，而是我们第一次在 prospective setting 中**去掉了目标 module path 这个人工提示**：系统先在整个模型里找值得怀疑的模块，再找 channel，再找物理类型。它仍然使用固定、已验证的 surrounding contracts，而且只在这一条 DepthSplat learned input 上得到验证；MVSplat 的 whole-model 泛化、scalar/literal 自动发现等仍然是下一步。

## 7. 大规模实验告诉我们：这不是一个只在单个样例上好看的 trick

自动化实验解决“能不能自己发现”的问题；另外一组大实验解决“发现的物理问题是不是普遍存在”的问题。

### 7.1 DL3DV：99 个独立场景

DepthSplat、MVSplat、F4Splat 三种架构分别在 99 个独立物理场景上测试 0.5x 和 2x 单位动作。每个架构一共 198 个 raw cases：**198/198 都违反冻结的物理边界条件；编译 repair 后 198/198 都通过。**

这不是说模型重建质量差，而是说“同一个物理世界只换了数值单位”时，原始 frozen pipeline 的一些输出没有按应有的物理规律变化。

### 7.2 ACID：94 个独立场景，而且保留了一个负结果

第二个数据集上，编译后的三种模型都是 188/188 pass，native identity 也是 94/94。

但是我们提前冻结过一个“原始 RGB 错误应该在 90% 情况下都很明显”的预测。DepthSplat 和 MVSplat 实际没有达到这个门槛，所以这个预测是 **negative**，我们原样保留。

这是好事：它说明结果不是“只报告所有成功”。后来检查发现，有些 case 的 RGB 看上去变化不大，但内部 depth / means / covariance 已经明显违反物理规律。因此“肉眼几乎看不出来”不等于“物理接口没有错”。

### 7.3 多 checkpoint：420 个 checkpoint × scene × scale case

5 个 released checkpoint 实例、同一批 21 个场景、4 个 scale，一共 420 个 case：**420/420 raw fail -> 420/420 compiled pass。**

这里要注意，420 不是 420 个独立场景，而是重复尺度/模型组合。我们在论文里刻意把这两个概念分开。

### 7.4 Native NVS：修复不能破坏原本正常的模型

DepthSplat 和 MVSplat 在原生单位下，对每个模型 1008 个 novel-view targets 做检查：安装 UnitRepair 后，所有测量到的模型 tensor、像素以及 PSNR/SSIM 都保持完全一致。

这相当于“转接头在不需要转换时必须真的等于一根直通线”。

## 8. 物理单位 ABI 的两个特别重要的实验

### 8.1 控制实验：内部 meter / centimeter 不匹配

我们人为构造了一类很典型的集成错误：外部相机还用原来的单位，但某个内部物理 carrier 突然按照厘米数值输出，而 downstream frozen component 仍按米解释。

然后比较：

- 在整个模型外面统一改 scale；
- 只在真正出问题的内部 ABI 上做 typed conversion。

结果是：全局 scale grid 不能普遍修掉这个内部错误；局部 ABI link 对 DepthSplat 可以恢复到精确零误差。MVSplat 也改善超过两个数量级，但一个事先冻结的 `1e-5` 超严格门槛仍然失败，我们把它保留为负结果。

后来用一个二进制浮点特别友好的 1/8 比例做控制时，MVSplat 也能精确归零。这说明厘米实验里剩下的小误差与 FP32 的 round-trip 放大一致。但这个控制**不能把原来的失败改名成成功**。

### 8.2 自然软件配置：MVSplat 仓库本身就存在两种 world-scale 约定

这比人为 meter/cm benchmark 更接近真实软件工程。

MVSplat 的 dataset 默认配置会把两张 context camera 的 baseline 归一到 1；但它发布 RE10K checkpoint 时的 experiment 配置又显式关闭了这个默认归一化。这个 override 是作者有意写的，所以我们不说“上游有 bug”。

但它确实形成一个真实的**配置兼容性表面**：如果有人复用“仓库默认 dataset preprocessor”，再接“released checkpoint”，就可能把 checkpoint 熟悉的 world gauge 改掉。

两个真实 RE10K sequence 中：

- 一个 baseline 大约是 2，raw default preprocessing 明显改变 checkpoint mapping；
- 一个 baseline 本来就约等于 1，所以 raw material-change gate 没触发，是一个天然 negative control；
- UnitRepair 在两者上都把 mapping 恢复到非常接近 released convention。

进一步做 36 个合法 context pair 的 dose-response 后，离 baseline=1 越远，raw mapping error 越明显；这支持我们对机制的解释。

同时我们**不声称 PSNR 一定变好**。第一个 sequence 上，错误 convention 甚至碰巧让 PSNR 上升了一点、SSIM 下降。这正好说明这里研究的是“组件兼容性/物理约定”，不是“加一个 repair 就神奇提高重建质量”。

## 9. 为什么“等变了”仍然不够：TokenGS 的反例

还有一个容易犯的逻辑错误：

> “只要某种 representation 换单位时表现得很规整，那它应该就是正确的 ABI。”

TokenGS 给了一个很强的反例。仓库里存在不同的 scene canonicalizer。我们发现两个不同 canonicalizer 都可以很好地关闭同一个 scale orbit，也就是都表现得“很等变”。

但是：

- 它们都改变了 released checkpoint 在 native unit 下原本的 mapping；
- 它们彼此之间也明显不同。

所以**等变性更像一个一致性测试，而不是身份证**。多个互不兼容的表示法可能都满足同一个数学群作用。

要知道哪个 ABI 才是 frozen checkpoint 真正兼容的，需要第二套约束：例如 native identity 和独立物理语义。

这也是为什么我们的 certificate 不会只检查“scale law 是否闭合”。

## 10. 还有一条不那么“模型炫技”、但很重要的进展：让证据本身可信

这段时间我们其实花了不少精力在一些看起来很“软件工程”的事情上：protocol preregistration、文件 hash、严格 verifier、Git 提交顺序、CI、负结果保留。它们不是旁枝末节，因为自动搜索类研究最容易出现一种问题：**跑完以后才发现哪个规则有效，再把规则写成“本来就这么设计的”**。这样很容易无意间把测试集变成开发集。

所以现在很多关键实验采用类似下面的流程：

1. 先在 development scene 上设计搜索规则；
2. 把 held-out scene、top-K、候选指数、阈值、runner 代码全部冻结；
3. 把“预期正确答案”单独写进 prereg 文件，但 execution runner 明确不能读；
4. **先 commit / push prereg，再运行 held-out GPU inference**；
5. 结果出来后只允许预先写好的 summarizer 判定，不能因为失败临时扩大 top-K 或换 scene；
6. verifier 再检查 protocol / runner / result 的 hash 是否一致。

这就像考试：先把题目、评分标准和标准答案封进不同信封，考生只能拿题目；考试结束后才由另一个人拿标准答案评分。

我们也专门保留 negative result。例如 ACID 的 raw-RGB prevalence 预测没有达到预先门槛，MVSplat 的 centimeter 严格 `1e-5` gate 也失败。保留这些失败会让论文显得没那么“全胜”，但科学上反而更可信：它告诉读者我们没有在结果出来以后移动球门。

最近还修了一个很具体的 CI 问题。公开仓库故意不把几百 GB 的第三方源码、checkpoint 和数据集一起提交；它们放在被 Git 忽略的 `third_party/` / `external_data/`。但某个 strict verifier 曾经在 GitHub Actions 的纯 clone 环境里直接读 `third_party/mvsplat/...`，于是本地能过、CI 会 `FileNotFoundError`。现在改成：**公开 clone 用已经提交的 provenance artifact 严格验证；本地如果 third-party 源码存在，再额外做 live source cross-check。** 我们甚至在服务器上把整个 `third_party/` 目录临时隐藏，再跑完整 release verifier，确认 repo-only 条件下仍然通过。

这件事可以类比你熟悉的软件发布：单元测试不仅要在开发者电脑上过，还要在一台“什么私有依赖都没有”的干净机器上过。对于科研项目，它同时保证了两件事：

- **科学证据可追踪**：论文里的数字能回到具体 JSON / protocol / commit；
- **公开仓库真的自洽**：别人不需要我们的服务器目录结构，也能检查我们已经发布的 claim ledger。

## 11. 目前论文真正可以说的新意是什么

现在最安全、也最强的说法不是：

> “我们第一次发现深度学习需要单位。”

也不是：

> “我们第一次做 unit equivariance。”

这些方向都有大量已有工作，而且已知 global unit action 还有很简单的黑箱 baseline。

更准确的核心是：

> **把 frozen 3D reconstruction 里的 world gauge 当成一个可执行的物理 ABI：用 metamorphic unit actions 找到隐藏的 learned physical interfaces，用独立证书合成它们的 location / type / closure，在 checkpoint 原生单位下保持严格 identity，并在不同局部组件的单位约定之间做可审计的链接。**

这里“ABI”不是包装词，而是对实际软件问题的描述：**shape/dtype 能对上，但数值表示约定仍可能不兼容。**

我们已经把自动化从“人给答案、机器验证”推进到：

- runtime 自动生成候选；
- location + `L^k` 联合合成；
- MVSplat 上 input + output + shared type + atomic closure 联合合成；
- CEGIS 自动长出 repair grouping；
- whole-model candidate ranking 开始去掉“人先告诉你搜哪个大模块”的假设。

## 12. 还没有解决什么

这一点对做研究尤其重要。

我们现在**不能**说：

- 任意陌生 3D 网络丢进来都能全自动理解所有物理语义；
- arbitrary source code 的单位类型已经完全自动推断；
- 所有 scalar / literal carrier 都能自动发现；
- 任意跨仓库、真实部署链路都已经验证；
- repair 会提高 PSNR / SSIM；
- MVSplat 上人工 meter/cm fault 就是 upstream 真实 bug。

当前最大剩余挑战是把“whole-model boundary discovery、semantic synthesis、scalar/literal discovery、CEGIS grouping、local ABI linking”真正接成一个对陌生架构也可靠的 end-to-end compiler；以及找到更多自然发生的跨组件部署案例。

## 13. 如果你要开始参与，建议先抓住哪几件事

不用先把 DepthSplat/MVSplat/F4Splat 的所有论文和源码看完。可以按下面顺序理解：

1. **先把单位动作想明白。** 同一个真实场景，米换厘米只是“换数字表示”，不是让世界变大。
2. **理解 `L^k`。** 先只记 `L^1` 长度、`L^-1` 逆长度、`L^0` 不变。
3. **理解 API vs physical ABI。** Tensor shape 是“能不能接”，单位 convention 是“接上以后双方是不是在说同一种数字语言”。
4. **看 certificate 而不是先看模型细节。** 一个候选为什么被接受？它至少要 native exact、typed closed、外部物理 law 正确。
5. **再看自动发现。** Scanner 为什么只负责 shortlist，而不能直接把 empirical exponent 当语义？DepthSplat 的 `raw L^2 -> semantic L^1` 就是最好的例子。
6. **最后再看具体模型。** 到这时 `gaussian_regressor`、`refine_unet`、`to_disparity` 才会变得有意义，而不是一堆陌生模块名。

如果以后你要帮忙写实验或审代码，可以一直问三个非常实用的问题：

- **这个 runner 在运行时有没有偷看到 expected answer？**
- **这个成功是靠一个内部自洽条件，还是还有独立的物理 observable 支持？**
- **这个数字是在说独立 scene，还是同一 scene 上重复的 scale/checkpoint case？**

这三个问题几乎就是我们这段时间把项目从“能跑的 idea”推进到“更像一篇严谨 CVPR 论文”的主线。

## 14. 一个最短总结

如果只记住一句话，可以记：

> **传统 ABI 规定“两个程序底层怎样交换比特”；我们现在研究的 physical unit ABI 规定“两个 frozen 3D 组件怎样交换带物理意义的数字”。程序不 crash、tensor shape 对得上，并不代表双方对这些数字的解释相同。UnitRepair3D 的目标，就是把这种隐藏约定变成可以自动发现、可以验证、可以局部转换、而且不会破坏原 checkpoint 的显式接口契约。**
