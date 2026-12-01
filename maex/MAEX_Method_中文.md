# MemSpec · 中文方法稿

intro

长程机器人操作要求智能体与环境持续交互、有效维护历史信息，并依次完成一系列相互依赖的子目标。以 VLM–VLA 分层架构为代表的具身智能体，通常由高层视觉语言模型（VLM）负责任务分解与恢复规划，底层视觉语言动作模型（VLA）负责连续运动控制，并借助记忆模块维持任务状态。然而，这一分工面临推理时延与执行连续性之间的突出矛盾：高层推理与底层控制的频率失配易引发串行执行等待，使智能体难以并行推进高层规划与底层运动；同时，多层次记忆难以按需组织并融入规划过程，限制了系统对未来执行结果与子任务依赖的推演，进而制约多步前瞻规划能力。为应对上述挑战，我们提出 MemSpec——一种面向长程机器人操作的记忆门控异步智能体。





## III. 方法

### A. System Overview

我们将长程机器人操作建模为序贯决策过程：给定自然语言指令 $\ell$，机器人在控制步 $t$ 接收观测 $o_t=(I_t,q_t)$，其中 $I_t$ 为多视角 RGB 图像，$q_t$ 为末端位姿与夹爪开度等本体状态（proprioceptive state）。在 VLM–VLA 分层框架下，高层规划器在决策时刻 $\tau_k$ 依据观测与记忆生成子目标 $g_k=\Pi_\phi(\ell,o_{\tau_k},m_{\tau_k})$，底层策略在控制步 $t$ 输出连续动作 $a_t\sim\pi_\theta(\cdot\mid o_t,g_k)$。

如图 1 所示，MemSpec 借鉴大脑皮层、前额叶–基底节回路与小脑在规划、门控及运动调节上的功能分工，由四个核心模块组成：

1. Planner。高层 VLM 负责低频任务分解，结合分层记忆进行推测式规划，在线扩展意图树 $\mathcal{T}_t$ 以预构后继计划与恢复分支。
1. Executive。作为 Asynchronous Gating Executive，由轻量级 VLM 高频跟踪子任务进展，通过 Evidence Gate 核验物理结果并更新记忆，通过 Intent Gate 筛选策略并在动作边界移交控制权。
1. Executor。执行 VLA 策略与解析运动原语，并在偏离时调用恢复原语，实现低时延续行。
1. Memory & Reflector。分层记忆 $m_t=(\mathcal{W}_t,\mathcal{E}_t,\mathcal{P})$ 维护多模态证据与任务进度，反思器离线沉淀程序子树以供跨任务复用。



We formulate long-horizon robotic manipulation as a sequential decision-making process. Given a natural-language instruction $\ell$, the robot receives an observation $o_t=(I_t,q_t)$ at each control step $t$. Here, $I_t$ denotes multi-view RGB images, and $q_t$ is the robot's proprioceptive state, including end-effector pose and gripper opening. Hierarchical agents use a high-level VLM planner to generate a subgoal $g_k=\Pi_\phi(\ell,o_{\tau_k},m_{\tau_k})$ at decision step $\tau_k$ from the observation and memory. Given the current observation $o_t$ and subgoal $g_k$, the low-level VLA policy outputs a continuous action $a_t\sim\pi_\theta(\cdot\mid o_t,g_k)$.

MemSpec adopts a brain-inspired architecture for planning, gating, and motor control. Its Planner, Executive, and Executor take inspiration from the cerebral cortex, prefrontal–basal ganglia circuits, and cerebellum, respectively. Figure 1 illustrates the four core modules:

- Planner. A high-level VLM performs low-frequency task decomposition and memory-guided speculative planning, expanding an intention tree $\mathcal{T}_t$ online to pre-construct successor plans and recovery branches.

- Executive. Acting as an asynchronous gating controller, a lightweight VLM monitors subtask progress at high frequency. The Evidence Gate verifies execution outcomes and updates memory, while the Intent Gate selects policies and coordinates control handoffs at action boundaries.
- Executor. It runs VLA policies and motion primitives, invoking recovery primitives upon deviation for low-latency resumption.
- Memory & Reflector. Hierarchical memory $m_t = (\mathcal{W}_t, \mathcal{E}_t, \mathcal{P})$ maintains multimodal evidence and task progress online, complemented by an offline Reflector that consolidates procedural subtrees for cross-task reuse.



\subsection{System Overview}

We formulate long-horizon robotic manipulation as a sequential decision-making process. Given a natural-language instruction $\ell$, the robot receives an observation $o_t = (I_t, q_t)$ at each control step $t$. Here, $I_t$ denotes multi-view RGB images, and $q_t$ is the robot's proprioceptive state, including end-effector pose and gripper opening. Hierarchical agents use a high-level VLM planner to generate a subgoal $g_k = \Pi_\phi(\ell, o_{\tau_k}, m_{\tau_k})$ at decision step $\tau_k$ from the observation and memory. Given the current observation $o_t$ and subgoal $g_k$, the low-level VLA policy outputs a continuous action $a_t \sim \pi_\theta(\cdot \mid o_t, g_k)$.

MemSpec adopts a brain-inspired architecture for planning, gating, and motor control. Its Planner, Executive, and Executor take inspiration from the cerebral cortex, prefrontal--basal ganglia circuits, and cerebellum, respectively. Figure~\ref{fig:overview} illustrates the four core modules:

\begin{itemize}

  \item \textbf{Planner.} A high-level VLM performs low-frequency task decomposition and memory-guided speculative planning, expanding an intention tree $\mathcal{T}_t$ online to pre-construct successor plans and recovery branches.

  \item \textbf{Executive.} Acting as an asynchronous gating controller, a lightweight VLM monitors subtask progress at high frequency. The Evidence Gate verifies execution outcomes and updates memory, while the Intent Gate selects policies and coordinates control handoffs at action boundaries.

  \item \textbf{Executor.} It runs VLA policies and motion primitives, invoking recovery primitives upon deviation for low-latency resumption.

  \item \textbf{Memory \& Reflector.} Hierarchical memory $m_t = (\mathcal{W}_t, \mathcal{E}_t, \mathcal{P})$ maintains multimodal evidence and task progress online, complemented by an offline Reflector that consolidates procedural subtrees for cross-task reuse.

\end{itemize}



### B. Speculative Planning with Intention Trees

在长程机器人操作中，子任务切换所触发的高层 VLM 重规划使底层 VLA 陷入执行停滞。为此，MemSpec 引入了推测式规划，在子任务执行期间，并行推演潜在结果并预置后继分支。具体而言，planner 将长程任务分解为一系列子目标，并以意图树 $\mathcal{T}_t=(V_t,E_t)$ 刻画其依赖结构。每个节点 \(n_i=(g_i,\beta_i,P_i,Q_i)\) 对应一个子任务，依次包含子目标\(g_i\) 、object-role bindings \(\beta_i\)、前置条件集 \(P_i\) 和成功条件集 \(Q_i\)。

**候选分支选择。**   在子任务 $n_i$ 启动执行时，Planner 依据当前目标和任务进度构造 query，融合 BM25 与语义向量相似度，从程序性记忆库  $\mathcal{P}$ 中检索程序子树 \(\rho_i\)。随后，Planner 结合当前观测与 \(\rho_i\) 中的经验，筛选至多 \(K\) 种可识别的失败模式构成集合 \(\mathcal F_i\)，并为每种模式预设恢复分支。

**局部子树扩展。**  针对成功推进、状态核查及失败恢复等候选分支  \(b\in\{\mathrm{success},\mathrm{inspect}\}\cup\mathcal F_i\)，Planner 提取 \(\rho_i\) 中与分支 $b$ 匹配的片段 \(\rho_i^b\)，按 \(\beta_i\) 将其中的角色实例化为当前场景实体，得到 \(\widehat\rho_i^b=\operatorname{Inst}(\rho_i^b,\beta_i)\)。以此为先验起点，  Planner 基于子任务启动时刻 $t_s$ 的观测 $o_{t_s}$ 与记忆 $m_{t_s}$，在深度上限 $H$ 内展开后续规划，并将所得子树挂载至当前节点：

\[ \Delta\mathcal T_i^{\,b} = \widehat\rho_i^b \oplus \operatorname{Expand}_{\Pi_\phi}^{H} \!\left(\ell,o_{t_s},m_{t_s},n_i,b,\widehat\rho_i^b\right), \qquad n_i\xrightarrow{\,b\,}\operatorname{root}\!\left(\Delta\mathcal T_i^{\,b}\right). \]

其中，\(\oplus\) 表示沿公共前缀合并两棵子树。完成扩展后，Planner 将更新后的意图树提交给 Executive，由其根据执行反馈选择后继分支。



\subsection{Speculative Planning with Intention Trees}

In long-horizon robotic manipulation, triggering VLM replanning at subtask transitions can leave the VLA policy waiting for the next subgoal. MemSpec reduces this delay through speculative planning, preparing conditional branches during ongoing subtask execution. Specifically, the Planner decomposes a task into subgoals and organizes their dependencies as an intention tree $\mathcal{T}_t = (V_t, E_t)$. Each node $n_i = (g_i, \beta_i, P_i, Q_i)$ represents a subtask defined by a subgoal $g_i$, object-role bindings $\beta_i$, a set of preconditions $P_i$, and a set of success conditions $Q_i$.

\paragraph{Candidate Branch Generation.}
When subtask $n_i$ starts at time $t_s$, the Planner queries procedural memory $\mathcal{P}$ based on the current goal and task progress. It retrieves a procedural subtree $\rho_i$ by combining BM25 with semantic similarity. Conditioned on $o_{t_s}$ and prior experience in $\rho_i$, the Planner identifies up to $K$ potential failure modes detectable from execution feedback to form $\mathcal{F}_i$, and prepares a recovery branch for each.

\paragraph{Local Subtree Expansion.}
The Planner expands candidate branches $b \in \{\mathrm{success}, \mathrm{inspect}\} \cup \mathcal{F}_i$, where $\mathrm{inspect}$ denotes a branch for gathering additional observations when the outcome is uncertain. For each branch $b$, the Planner extracts the matching fragment $\rho_i^b$ from $\rho_i$ and instantiates its roles with scene entities via $\beta_i$, yielding $\widehat{\rho}_i^b = \operatorname{Inst}(\rho_i^b, \beta_i)$. If no matching fragment is available, we set $\widehat{\rho}_i^b = \varnothing$ and the Planner generates the branch without a retrieved template. Given $\widehat{\rho}_i^b$, observation $o_{t_s}$, and memory $m_{t_s}$, the Planner expands the branch into a local subtree of maximum depth $H$ and attaches it to $n_i$:

\begin{gather}
\Delta\mathcal{T}_i^{\,b} = \widehat{\rho}_i^b \oplus \operatorname{Expand}_{\Pi_\phi}^{H}\!\left(\ell, o_{t_s}, m_{t_s}, n_i, b, \widehat{\rho}_i^b\right), \\
n_i \xrightarrow{\,b\,} \operatorname{root}\!\left(\Delta\mathcal{T}_i^{\,b}\right),
\end{gather}

where $\operatorname{Expand}_{\Pi_\phi}^{H}$ generates additional candidate paths from the same planning state, and $\oplus$ merges them with $\widehat{\rho}_i^b$ along their shared prefix. The Planner returns the expanded branches to the Executive, which selects the next branch based on execution feedback.



### C. Asynchronous Executive Control

MemSpec 通过事件驱动调度解耦高层规划与底层控制，使不同时间尺度上的 VLM 推理与 VLA 执行得以并行推进**（如图 2 所示）**。在异步模式下，子任务启动时触发意图树的推测式扩展，然而物理世界在此期间持续演化。这引入了两类核心挑战：其一，系统必须从连续、局部可观测的交互流中可靠地确认物理结果，避免重复观测造成进度误计；其二，异步规划面临状态漂移，延迟返回的候选分支可能不再适用。为此，Executive 引入两类门控机制。Evidence Gate 基于异步观测驱动记忆更新与分支判定；Intent Gate 负责候选子树的兼容性复核、进入条件校验与控制交接。

证据门控（Evidence Gate）。Executive 通过轻量级 vlm 异步分析近期观测窗口内（sliding window）的多视角图像与机器人本体反馈，监测子任务 $n_i$ 的进展。具体而言，Executive 预估事件切换的关键帧，连同子任务初始帧与最新帧构建关键帧集 $\mathcal{K}$。  随后，Evidence Gate 将关键帧 $\mathcal{K}$ 写入工作记忆；对检测到的事件 $e$，在检查 spatial evidence $p(\beta_i)$ 后写入情景记忆：

$$ \mathcal{W}_{t^+} = \operatorname{Recent}_{B_{\mathrm{W}}}\!\bigl(\mathcal{W}_{t^-} \cup \mathcal{K}\bigr), \quad \mathcal{E}_{t^+}[\mathrm{id}(e)] \leftarrow \bigl(p(\beta_i),\, \tau_e,\, \mathcal{K}\bigr). $$

其中，$\operatorname{Recent}_{B_{\mathrm{W}}}$ 保留最近 $B_{\mathrm{W}}$ 帧及原始证据，$\tau_e$ 为时间戳。同一事件共享唯一标识 $\mathrm{id}(e)$，多次写入会实时更新证据。  基于更新后的记忆，Evidence Gate 对节点中的各类条件 $p$ 判定其状态 $v_t(p)\in\{\mathrm{true},\mathrm{false},\mathrm{unknown}\}$，进而确定当前节点 $n_i$ 的结果分支。

意图门控（Intent Gate）。Intent Gate 负责调控高层规划与底层策略之间的子任务交接。当异步规划返回意图树时，Executive 先依据最新的情景记忆核对任务进度。若检测到物体位姿漂移，则执行 re-grounding；若出现物体空间证据或前置依赖冲突，则触发局部重规划（local replanning）。Intent Gate 根据 Evidence Gate 的判定结果选定后继节点 $n_j$，并核验其任务前置与策略执行条件 $\operatorname{Pre}(n_j,\pi)=P_j\cup P_{j,\pi}$。在各条件 $p\in\operatorname{Pre}(n_j,\pi)$ 均满足 $v_t(p)=\mathrm{true}$ 的候选策略中，结合程序性记忆中的历史表现与执行代价选出策略 $\pi^*$。之后，Executive 请求 executor 在动作边界（action boundary）交还控制权，并执行下一步动作策略。



\subsection{Asynchronous Executive Control}

To decouple slow VLM planning from fast VLA control, the Executive coordinates both streams asynchronously across timescales via event-driven gating (Fig.~\ref{fig:async}). As the environment evolves during planning, the Evidence Gate tracks task progress and the Intent Gate validates candidate branches before authorizing execution.

\paragraph{Evidence Gate} The Evidence Gate drives memory updates and outcome branching from asynchronous observations. A lightweight VLM inspects multi-view images and proprioceptive feedback over a sliding window to monitor subtask $n_i$, extracting transition keyframes $\mathcal{K}$. The Evidence Gate writes $\mathcal{K}$ into working memory $\mathcal{W}_t$; for each detected event $e$, it checks spatial evidence $p(\beta_i)$ before updating episodic memory $\mathcal{E}_t$:
\begin{gather}
\mathcal{W}_{t^+} = \operatorname{Recent}_{B_{\mathrm{W}}}\!\bigl(\mathcal{W}_{t^-} \cup \mathcal{K}\bigr), \\
\mathcal{E}_{t^+}[\mathrm{id}(e)] \leftarrow \bigl(p(\beta_i),\, \tau_e,\, \mathcal{K}\bigr),
\end{gather}
where $\operatorname{Recent}_{B_{\mathrm{W}}}$ retains the latest $B_{\mathrm{W}}$ frames and raw evidence, and $\tau_e$ denotes the event timestamp. A unique identifier $\mathrm{id}(e)$ ensures repeated writes update the same event in place. From updated memory, the Evidence Gate evaluates each condition $p$ of $n_i$ to $v_t(p) \in \{\mathrm{true}, \mathrm{false}, \mathrm{unknown}\}$ to determine the outcome branch.

\paragraph{Intent Gate} The Intent Gate validates branch compatibility, checks entry conditions, and coordinates control handoffs. When candidate branches return, it reconciles them against the latest episodic memory: object pose changes prompt re-grounding, whereas incompatible object bindings or invalid plan dependencies trigger local replanning. Guided by the verified outcome, the Intent Gate selects a successor node $n_j$. A policy $\pi$ is eligible only if $v_t(p) = \mathrm{true}$ for all $p \in P_j \cup P_{j,\pi}$, where $P_{j,\pi}$ denotes policy-specific preconditions. Among eligible policies, it selects $\pi^*$ based on historical success rates and execution cost in procedural memory, then requests the Executor to yield control at an action boundary and switch to $\pi^*$.



### D. 失败恢复

在长程操作中，VLA 擅长局部接触控制，但极易因遮挡或目标偏移陷入分布外（OOD）状态；而现有的具身智能体框架[VoLoAgent、Harness VLA等]往往在失败发生后才调用高层vlm重规划，既引入显著时延，又容易因单帧视觉误判打断正常执行。依托意图树 $\mathcal{T}_t$ 预先扩展的分支 $b\in\{\mathrm{success},\mathrm{inspect}\}\cup\mathcal{F}_i$，MemSpec 可在动作边界就地切入恢复子树 $\Delta\mathcal{T}_i$，并借助动作原语为 VLA 重建分布内进入状态，实现低时延闭环纠偏。

**Proprioceptive–Visual Diagnosis。** 仅依赖 executor 报错或单帧视觉检测容易遗漏静默失败（silent failure），也易因瞬时遮挡引发误报。为此，Executive 采用“proprioceptive detection + Evidence-Gated Verification”的双层机制，在滑动窗口内监测三类信号：

（1）运动跟踪残差：在预期位移阶段，若指令位移 $\Delta x^{\mathrm{cmd}}$ 与实测位移 $\Delta x^{\mathrm{obs}}$ 持续偏离（$\Vert{}\Delta x^{\mathrm{cmd}}-\Delta x^{\mathrm{obs}}\Vert{}>\delta_x$）且目标无进展，则预警受阻或卡滞；

（2）运动停滞与振荡：在滑动窗口内若末端净位移趋近于零，或出现高频往复抖动，则预警局部死锁；

（3）抓持保持异常：若夹爪闭合至空载间隙，或搬运过程中缺乏物体随动证据，则预警空抓或滑脱；

 收到预警后，Executive 中断 executor 于安全边界悬停，由 Evidence Gate 结合关键帧 $\mathcal{K}$ 与工作记忆 $\mathcal{W}_t$ 验证，确认偏离则激活失败分支 $f\in\mathcal{F}_i$，由 Intent Gate 调度预置子树 $\Delta\mathcal{T}_i^f$。

**原子恢复原语与组合策略。**MemSpec 以解析运动原语为主体构建 6 类恢复策略==（见表 1）==，从而为 VLA   重建易接手的过渡状态。完整恢复轨迹则交由 Reflector consolidate 至程序性记忆 $\mathcal{P}$。



\subsection{Failure Recovery}

VLA policies are effective at local contact-rich control, yet occlusion or target displacement can push execution into out-of-distribution states. Existing embodied agent frameworks~\cite{voloagent,harnessvla} invoke VLM replanning only after a failure occurs, incurring planning latency. Moreover, single-frame visual checks can falsely interrupt normal execution. MemSpec verifies anomalies before triggering recovery and directly dispatches a pre-expanded recovery subtree $\Delta\mathcal{T}_i^f$ from $\mathcal{T}_t$, avoiding extra replanning for covered failures.

\paragraph{Proprioceptive--Visual Diagnosis}   Relying solely on Executor exceptions can miss silent failures, while single-frame vision is sensitive to brief occlusions. To address both, we combine proprioceptive anomaly detection with evidence-gated verification. The Executive monitors three signals over a sliding window:
\begin{enumerate}
    \item \textbf{Tracking error.} Detects obstruction or jamming from divergence between commanded and observed displacements ($\|\Delta x^{\mathrm{cmd}}-\Delta x^{\mathrm{obs}}\|>\delta_x$).
    \item \textbf{Motion stall and oscillation.} Identifies a local deadlock from negligible net end-effector motion or rapid oscillation.
    \item \textbf{Grasp retention.} Flags a missed grasp or slip from empty gripper closure.
\end{enumerate}

Upon detecting an anomaly, the Executive pauses execution at the next action boundary while the Evidence Gate verifies the failure against keyframes $\mathcal{K}$ and working memory $\mathcal{W}_t$. If a failure mode $f\in\mathcal{F}_i$ is confirmed, the Intent Gate activates branch $f$ and dispatches $\Delta\mathcal{T}_i^f$.

\paragraph{Recovery Primitives and Strategies} MemSpec composes six recovery strategies from analytic motion primitives (Table~\ref{tab:recovery}) to bring the robot back into in-distribution states. The Reflector (Sec.~\ref{sec:memory}) consolidates completed recovery trajectories offline into procedural memory $\mathcal{P}$.



### E. Hierarchical Memory and Consolidation

长程机器人操作具有非马尔可夫性，这对记忆提出双重诉求：回合内，系统须在局部观测下维持一致的证据与任务进度，防止错误累积；跨回合间，系统须将历史交互沉淀为可迁移的经验，避免重复试错。借鉴生物记忆系统的功能分化 [1, 2]，MemSpec 将记忆形式化为三层结构 $m_t=(\mathcal{W}_t,\mathcal{E}_t,\mathcal{P})$，实现在线快门控更新与离线慢巩固。

工作记忆 $\mathcal{W}_t$ 以局部窗口 $B_{\mathrm{W}}$ 缓存多视角图像、本体状态及事件关键帧 $\mathcal{K}$，为 Evidence Gate 提供原始证据。情景记忆 $\mathcal{E}_t$   按事件粒度维护动态的物体空间关系与任务进度。程序性记忆 $\mathcal{P}$ 由 Reflector 离线巩固生成。针对每次子任务执行或失败恢复，Reflector 将决策前后的记忆状态、动作与执行结果关联为可溯源经验；随后按失败模式聚类【zetta】，提炼适用条件并构造候选程序子树 $\rho$，经回放与闭环验证确认无性能退化后，正式并入程序库 $\mathcal{P}$。在线执行时，$\mathcal{P}$ 一方面供 Planner 检索并经 $\operatorname{Inst}(\rho_i^b,\beta_i)$ 实例化后接入意图树，另一方面辅助 Intent Gate 结合历史表现优选策略 $\pi^*$，从而支撑跨任务的前瞻规划与失败恢复。



\subsection{Hierarchical Memory and Consolidation}
\label{sec:memory}

Long-horizon manipulation is inherently non-Markovian, as identical observations can correspond to different stages of a task.   Memory must therefore operate across two timescales. Within an episode, it maintains consistent evidence and progress under partial observability to prevent compounding errors. Across episodes, it distills transferable experience to avoid repeated trial and error.  Inspired by biological memory~\cite{baddeley2012,tulving2002}, MemSpec organizes $m_t = (\mathcal{W}_t, \mathcal{E}_t, \mathcal{P})$   into three tiers, combining gated online updates with offline consolidation.

Working memory $\mathcal{W}_t$ buffers multi-view images, proprioceptive states, and transition keyframes $\mathcal{K}$ over the last $B_{\mathrm{W}}$ frames. Episodic memory $\mathcal{E}_t$ tracks object spatial relations and task progress as discrete events. Procedural memory $\mathcal{P}$ stores reusable subtrees consolidated offline by the Reflector. After each subtask or recovery attempt, the Reflector records the memory states before and after the decision, together with the executed actions and outcomes, as structured traces. It groups these traces via failure clustering~\cite{zetta} to infer applicability conditions and distill candidate subtrees $\rho$. A candidate is added to $\mathcal{P}$ only after replay and closed-loop evaluation confirm that it does not degrade performance.

During online execution, $\mathcal{P}$ serves two roles. The Planner retrieves relevant subtrees and instantiates them into the intention tree via $\operatorname{Inst}(\rho_i^b, \beta_i)$, while the Intent Gate consults their historical statistics to select $\pi^*$. Together, these mechanisms support cross-task speculative planning and failure recovery.





### 参考文献

1. A. Baddeley, *Working Memory: Theories, Models, and Controversies*, 2012. [DOI:10.1146/annurev-psych-120710-100422](https://doi.org/10.1146/annurev-psych-120710-100422)
2. E. Tulving, *Episodic Memory: From Mind to Brain*, 2002. [DOI:10.1146/annurev.psych.53.100901.135114](https://doi.org/10.1146/annurev.psych.53.100901.135114)
3. Z. Gao et al., *A cortico-cerebellar loop for motor planning*, 2018. [DOI:10.1038/s41586-018-0633-x](https://doi.org/10.1038/s41586-018-0633-x)
4. T. E. Hazy, M. J. Frank, and R. C. O'Reilly, *Towards an Executive without a Homunculus: Computational Models of the Prefrontal Cortex/Basal Ganglia System*, 2007. [DOI:10.1098/rstb.2007.2055](https://doi.org/10.1098/rstb.2007.2055)
