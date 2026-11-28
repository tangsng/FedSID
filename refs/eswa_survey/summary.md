# Survey of Expert Systems with Applications federated-learning research articles

Source: ScienceDirect article pages (full text access via Tianjin University), accessed 2026-11-26.

## FGS-FL: Enhancing federated learning with differential privacy via flat gradient stream

- DOI: https://doi.org/10.1016/j.eswa.2025.128273
- PII: S0957417425018925
- Figures: 7, Tables: 0, body words: ~9347

### Outline

- H2 | 1. Introduction
- H2 | 2. Related work
- H2 | 3. Preliminary
- H3 | 3.1. Federated learning
- H3 | 3.2. Attack model
- H3 | 3.3. Differential privacy
- H3 | 3.4. Differential privacy stream release
- H2 | 4. Proposed scheme
- H3 | 4.1. Flat gradient optimization
- H3 | 4.2. Gradient stream release
- H2 | 5. Theoretical analysis
- H3 | 5.1. Privacy guarantees analysis
- H4 | 5.1.1. Sensitivity analysis
- H4 | 5.1.2. Privacy guarantees
- H3 | 5.2. GSR analysis
- H4 | 5.2.1. Noise accumulation in traditional DP
- H4 | 5.2.2. Noise accumulation in GSR
- H2 | 6. Experiments
- H3 | 6.1. Datasets
- H4 | 6.1.1. Common datasets
- H4 | 6.1.2. Industry datasets
- H3 | 6.2. Experimental setup
- H4 | 6.2.1. Setup for common datasets
- H4 | 6.2.2. Setup for industry datasets
- H3 | 6.3. Baselines
- H3 | 6.4. Experimental results
- H4 | 6.4.1. Results on common datasets
- H4 | 6.4.2. Results on industry datasets
- H3 | 6.5. Ablation study
- H4 | 6.5.1. Impact of local epochs 𝑅
- H4 | 6.5.2. Impact of perturbation radius 𝜌
- H4 | 6.5.3. Impact of learning rate 𝜂
- H4 | 6.5.4. Impact of FGO and GSR
- H2 | 7. Discussion
- H3 | 7.1. Discussion of additional datasets
- H3 | 7.2. Discussion of FGO
- H3 | 7.3. Discussion of limitations and future work
- H2 | 8. Conclusion

### Highlights



### Abstract

Abstract Federated Learning (FL) enables decentralized model training across multiple clients while preserving data privacy. Recent research has shown that membership inference attacks and attribute inference attacks attempt to compromise sensitive information, thereby undermining the privacy guarantees of FL. To mitigate these risks, FL with Differential Privacy (DP) has emerged as a robust solution. Through operations like gradient clipping and noise addition, DP ensures that attackers cannot infer helpful information about private training data. However, while these operations enhance privacy, they can lead to the sharp gradient phenomenon and accumulation noise issue, which degrade model performance and hinder convergence. In this paper, we propose a novel framework named Flat Gradient Stream Federated Learning (FGS-FL), which enhances performance while maintaining strong privacy protection. FGS-FL introduces a Flat Gradient Optimization (FGO) mechanism to guide model parameters towards flatter regions, effectively mitigating sharp gradients and improving model generalization. Additionally, FGS-FL employs a Gradient Stream Release (GSR) strategy to release aggregated gradients incrementally, controlling the noise accumulation levels and ensuring stable model convergence. Experimental results on diverse real-world datasets, including common and industry datasets, demonstrate that FGS-FL significantly outperforms existing baseline methods in both accuracy and training stability. Furthermore, FGS-FL provides a robust solution for privacy-preserving FL, making it well-suited for applications such as medical imaging and financial data analysis that demand stringent data protection.

### Figure captions

- Fig. 1. The loss landscape illustrates sharp gradients during training. (a) presents the loss contour at round 50 in (c), (b) represents the loss contour at round 100 in (c).
- Fig. 2. The training process of the proposed FGS-FL framework.
- Fig. 3. Industry datasets presentation.
- Fig. 4. Training loss and accuracy trends on MNIST (IID) during different epochs.
- Fig. 5. Training loss and accuracy trends on industry datasets during different epochs.
- Fig. 6. Evaluate the impact of hyperparameters for FGS-FL on the SVHN (IID) dataset.
- Fig. 7. Ablation study of FGO and GSR on the MNIST (IID) dataset.
- Fig. 1. The loss landscape illustrates sharp gradients during training. (a) presents the loss contour at round 50 in (c), (b) represents the loss contour at round 100 in (c).
- Fig. 2. The training process of the proposed FGS-FL framework.
- Fig. 3. Industry datasets presentation.
- Fig. 4. Training loss and accuracy trends on MNIST (IID) during different epochs.
- Fig. 5. Training loss and accuracy trends on industry datasets during different epochs.
- Fig. 6. Evaluate the impact of hyperparameters for FGS-FL on the SVHN (IID) dataset.

### Table captions


## FedLBW: A loss-based weighting strategy for federated learning on non-IID data in wireless networks

- DOI: https://doi.org/10.1016/j.eswa.2025.130487
- PII: S0957417425041028
- Figures: 4, Tables: 1, body words: ~10643

### Outline

- H2 | 1. Introduction
- H2 | 2. Related works
- H2 | 3. FedLBW: Federated learning with loss-based weighting
- H3 | 3.1. Motivation and overview
- H3 | 3.2. Problem formulation
- H3 | 3.3. FedLBW algorithm
- H3 | 3.4. Server-side proxy dataset in FedLBW
- H3 | 3.5. Advantages and limitations
- H2 | 4. Convergence analysis of FedLBW
- H3 | 4.1. Notations for analysis
- H3 | 4.2. Assumptions
- H3 | 4.3. Key technical bounds
- H3 | 4.4. Main result
- H2 | 5. Experimental setup
- H3 | 5.1. System design
- H3 | 5.2. Datasets and data partitioning
- H3 | 5.3. Models and hyper-parameters
- H3 | 5.4. Baselines
- H2 | 6. Results and discussion
- H3 | 6.1. Performance comparison across datasets and non-IID distributions
- H3 | 6.2. Impact of client dropouts
- H3 | 6.3. Impact of CPR and total clients
- H3 | 6.4. Robustness to different proxy data distributions
- H2 | 7. Conclusions and future scope

### Highlights



### Abstract

Highlights • Novel inverse-loss weighting (FedLBW) improves FL aggregation. • Achieves up to 7.6 % higher accuracy in extreme non-IID data scenarios. • Maintains higher accuracy even in extreme client dropouts. • Outperforms key FL baselines (FedAvg, FedProx, FedLAW) in evaluations. • Accelerates FL convergence, particularly with heterogeneous data. Abstract Federated Learning (FL) enables collaborative machine learning (ML) across distributed clients while preserving privacy. However, efficient model convergence in FL remains challenging, especially in wireless networks where non-independent and identically distributed (non-IID) data and frequent client dropouts are common. Traditional FL algorithms, such as FedAvg, rely solely on dataset size to weight client updates. This introduces biases towards clients with larger datasets and makes the process sensitive to non-IID data, outliers, and client dropouts. To address these challenges, we propose Federated Learning with Loss-Based Weighting (FedLBW), a novel aggregation method that assigns each client’s update a weight proportional to the inverse of its validation loss, computed using a small proxy dataset on the server, rather than its dataset size. This ensures that lower-loss models exert greater influence during aggregation, prioritizing the most reliable updates and boosting overall performance. Through extensive experiments across multiple datasets, including FashionMNIST (CNN), CIFAR-10 (ResNet-18), and CIFAR-100 (ResNet-34), we demonstrate that FedLBW achieves higher accuracy and faster convergence compared to baseline algorithms such as FedAvg, FedAvgM, FedProx, FedNova, FedLAW and FedDkw, with notable improvements of up to 7.6 % higher accuracy on CIFAR-10 in extreme non-IID cases. Moreover, FedLBW showcases exceptional resilience to increasing dropout probabilities, consistently maintaining significantly higher accuracy even in challenging conditions. These results establish FedLBW as an effective and resilient solution for FL in wireless network environments, offering marked improvements in model accuracy, convergence speed, and robustness to non-IID data and client dropouts.

### Figure captions

- Fig. 1. Overview of the proposed Federated Learning with Loss-Based Weighting (FedLBW) framework consisting of a server and C clients. The server distributes the global model to participating clients, which train on their local data. During aggregation, client updates are weighted based on their inverse validation loss values computed on a small proxy dataset, prioritizing better-performing models. The weighted updates are then aggregated to form the new global model for the next round of training.
- Fig. 2. Global accuracy over rounds for the FashionMNIST dataset using a CNN model architecture under different levels of non-IID data distribution controlled by the Dirichlet parameter (α).
- Fig. 3. Global accuracy over rounds for the CIFAR-10 dataset using a ResNet-18 architecture under different levels of non-IID data distribution controlled by the Dirichlet parameter (α).
- Fig. 4. Global accuracy over rounds for the CIFAR-100 dataset using a ResNet-34 architecture under different levels of non-IID data distribution controlled by the Dirichlet parameter (α).
- Fig. 1. Overview of the proposed Federated Learning with Loss-Based Weighting (FedLBW) framework consisting of a server and C clients. The server distributes the global model to participating clients, which t...
- Fig. 2. Global accuracy over rounds for the FashionMNIST dataset using a CNN model architecture under different levels of non-IID data distribution controlled by the Dirichlet parameter (α).
- Fig. 3. Global accuracy over rounds for the CIFAR-10 dataset using a ResNet-18 architecture under different levels of non-IID data distribution controlled by the Dirichlet parameter (α).
- Fig. 4. Global accuracy over rounds for the CIFAR-100 dataset using a ResNet-34 architecture under different levels of non-IID data distribution controlled by the Dirichlet parameter (α).

### Table captions

- Table 1. 

## FABLE: Fairness-aware branching federated learning under events and concept drift

- DOI: https://doi.org/10.1016/j.eswa.2026.131238
- PII: S0957417426001521
- Figures: 13, Tables: 0, body words: ~32853

### Outline

- H2 | 1. Introduction
- H2 | 2. Related work
- H3 | 2.1. Personalized federated learning
- H3 | 2.2. Clustered and multi-model FL
- H3 | 2.3. Fairness-aware federated learning
- H3 | 2.4. Robust and adaptive FL
- H2 | 3. Method: FABLE
- H3 | 3.1. Causal-prior warm start and causal-guided event sets (optional deployment module)
- H2 | 4. Theoretical analysis
- H2 | 5. Experiments and results
- H3 | 5.1. Benchmarks: FEMNIST, CIFAR-100, shakespeare
- H3 | 5.2. Baselines: Modern FL algorithms vs. classical ML
- H3 | 5.3. Event-triggered FL for landfill and dust-haze episodes
- H3 | 5.4. Cross-station causal analysis (Post-Training)
- H3 | 5.5. Communication and compute overheads
- H2 | 6. Ablation studies
- H2 | 7. Discussion
- H3 | 7.1. Generality of the approach
- H3 | 7.2. Deployment considerations
- H3 | 7.3. Scalability
- H3 | 7.4. Future extensions
- H3 | 7.5. Implications for real systems
- H2 | 8. Conclusion

### Highlights



### Abstract

Highlights • FABLE: fairness-aware branching FL for heterogeneity and drift. • Event-triggered branching splits/merges models to track concept drift. • Polyak–Łojasiewicz and δ-separation yield convergence and cluster recovery. • Improves accuracy, fairness, and robustness vs. FedAvg/FedProx/clustered FL. • Validated on pollution event detection in heterogeneous sensor networks. Abstract Federated learning (FL) enables collaborative model training across decentralized clients without sharing raw data. In practice, however, non-i.i.d. data, heterogeneous operating conditions, and temporal changes in client behavior can jointly undermine robustness and fairness. This paper introduces Fairness-Aware Branching Federated Learning under Events and Concept Drift (FABLE), an adaptive framework that dynamically branches a global model into a small set of specialized sub-models and assigns each client to the branch that best matches its current data. FABLE integrates fairness-aware branching triggers, periodic client reassignment with a hysteresis rule to prevent oscillatory membership, and event- and drift-aware mechanisms to handle abrupt events and gradual concept drift. The branching structure is learned online from empirical loss signals; branches can be created, merged, or retired without prior knowledge of the underlying client clusters, improving personalization while protecting worst-case client performance. Experiments on standard FL benchmarks (FEMNIST, CIFAR-100, and Shakespeare) and a real-world environmental monitoring network show that FABLE consistently achieves a better accuracy–fairness trade-off and more stable client-to-model assignments than strong baselines, including FedAvg and representative clustered and personalized FL methods. We further provide a theoretical analysis under the Polyak–Łojasiewicz condition, establishing convergence guarantees and conditions for correct cluster recovery under a mild client-separation assumption.

### Figure captions

- Fig. 1. FABLE decision logic and branch lifecycle. Flowchart illustrating how per-round training, validation monitoring, fairness and loss-based branch creation, reassignment with hysteresis, optional event-triggered specialization, and merge/retire decisions interact. This visual summary complements the pseudo-code in Algorithm 1 and reduces the cognitive load of parsing the decision logic.
- Fig. 2. Timeline view of FABLE branching and client migration. (a) Active branches over training rounds. Squares indicate active branches; appearance and disappearance correspond to split and merge/retire events. (b) Client migration at reassignment checkpoints (every H rounds). Reassignments occur only at checkpoints and stabilize after a finite number of updates.
- Fig. 3. Reliability diagrams for calibration. Empirical accuracy versus predicted confidence (10-bin reliability diagrams) for FEMNIST (client-balanced) and EMA (macro across stations). Curves are computed using client-balanced pooling to reflect macro-level calibration. FABLE tracks the diagonal more closely than FedAvg, reducing over-confidence at high confidence levels, consistent with the lower ECE values reported in Tables 1 and 2.
- Fig. 4. EMA case study timeline: events, branches, and station assignments. (a) Detected dust and landfill event windows with corresponding branch creation and merge-back events. (b) Exact station-to-branch assignments over time (Arima, Point Lisas, San Fernando, Port of Spain). During dust events (rounds 10–15), a branch w2 serves the three affected stations; during a POS-only event (rounds 20–25), a branch w3 serves POS. Once events pass, branches merge back and the system stabilizes.
- Fig. 5. Structural evolution and stabilization of FABLE on EMA. (a) Number of active branches Kt over training rounds, with only a small number of split and merge events. (b) Branch assignments for each station at reassignment checkpoints (every H rounds): POS temporarily separates (branch B) during its localized event and merges back afterward. (c) Number of clients changing branch at each reassignment checkpoint, dropping to zero as the structure stabilizes. These plots illustrate that only a finite number of structural changes occur and the system converges to a stable configuration.
- Fig. 6. Loss-space separation on EMA (validation loss Li,k). Heatmap of cross-evaluated validation loss for each station i (rows) under each branch model wk (columns). Each station’s assigned branch yields the lowest loss (bolded), and each station’s separation margin δi (difference to the next-best branch) is positive (Table 4), indicating that learned branches are well separated in loss space.
- Fig. 7. Loss separation margins δi for EMA stations. Each station exhibits a positive margin between the loss on its assigned branch and the next-best branch, indicating meaningful specialization and empirical loss-space separation.
- Fig. 8. Robustness to label noise on EMA (one client corrupted). One station’s training labels are corrupted at rate ν (San Fernando), while others remain clean. (a) FedAvg’s macro AUC degrades steadily as ν increases, whereas FABLE maintains higher macro utility. (b) Clean-client macro AUC shows that FedAvg suffers spillover, while FABLE preserves performance for unaffected stations. (c) FABLE’s Jain index decreases with ν as the corrupted client is isolated, whereas FedAvg’s fairness remains artificially higher due to uniform degradation. (d) FABLE spawns an additional branch once ν exceeds a threshold (around 0.2), structurally isolating the noisy client.
- Fig. 9. Evolution of active branches Kt during training. The x-axis denotes training rounds and the y-axis denotes the number of active branches. Across all datasets, Kt remains small (peaking at 3 or 4) and stabilizes after a limited number of splits; the EMA case additionally shows branch merging, returning to a single branch after events. FEMNIST and CIFAR-100 exhibit identical branch-count trajectories and therefore overlap in the plot.
- Fig. 10. Server memory and computation costs as a function of active branches. (a) Empirical branch-count statistics Kt observed across datasets (mean and peak). (b) Server memory usage scales linearly with the number of branches K (one model copy per branch). (c) Server aggregation work also scales linearly with K (one FedAvg-style aggregation per branch). In practice, observed Kt values remain small, keeping overheads modest (Table 9).
- Fig. 11. Assignment churn over training for different hysteresis thresholds ϵ on EMA. The x-axis denotes successive reassignment checkpoints (every H rounds) and the y-axis shows the number of clients that changed branch assignment at that checkpoint. Without hysteresis (𝜖=0 ), assignments oscillate for many checkpoints. Introducing a small hysteresis threshold (ϵ ≈ 0.02–0.05) sharply reduces churn and leads to rapid stabilization.
- Fig. 12. Dynamic branching timing contribution on EMA. (a) Macro-AUC versus training rounds: dynamic timing (Full FABLE) reaches the target AUC faster than both early multi-model initialization and loss-only adaptation. (b) Branch-count trajectories Kt show that dynamic timing introduces temporary additional branches only when needed, whereas Early-K initialization maintains the maximum complexity throughout training.
- Fig. 13. Robustness versus structural complexity trade-off. The x-axis shows the realized number of branches K for different branching threshold settings, and the y-axis shows the corresponding worst-client performance (from Table 13). More aggressive splitting improves tail performance at the cost of higher model complexity, whereas conservative settings yield fewer branches but weaker worst-case performance.
- Fig. 1. FABLE decision logic and branch lifecycle. Flowchart illustrating how per-round training, validation monitoring, fairness and loss-based branch creation, reassignment with hysteresis, optional event-t...
- Fig. 2. Timeline view of FABLE branching and client migration. (a) Active branches over training rounds. Squares indicate active branches; appearance and disappearance correspond to split and merge/retire eve...
- Fig. 3. Reliability diagrams for calibration. Empirical accuracy versus predicted confidence (10-bin reliability diagrams) for FEMNIST (client-balanced) and EMA (macro across stations). Curves are computed us...
- Fig. 4. EMA case study timeline: events, branches, and station assignments. (a) Detected dust and landfill event windows with corresponding branch creation and merge-back events. (b) Exact station-to-branch a...
- Fig. 5. Structural evolution and stabilization of FABLE on EMA. (a) Number of active branches Kt over training rounds, with only a small number of split and merge events. (b) Branch assignments for each stati...

### Table captions


## DCCF: Dynamic co-optimizing client selection and gradient compression for efficient-robust FL under non-IID data

- DOI: https://doi.org/10.1016/j.eswa.2026.132239
- PII: S0957417426011528
- Figures: 9, Tables: 0, body words: ~8496

### Outline

- H2 | 1. Introduction
- H2 | 2. Related work
- H2 | 3. Problem analysis
- H3 | 3.1. Model drift
- H3 | 3.2. Compression error
- H2 | 4. Methodology design
- H3 | 4.1. Client selection
- H3 | 4.2. Adaptive model compression
- H3 | 4.3. Framework for DCCF
- H3 | 4.4. Convergence analysis
- H2 | 5. Experiments
- H3 | 5.1. Experiment settings
- H4 | 5.1.1. Dataset and model
- H4 | 5.1.2. Benchmarks
- H4 | 5.1.3. Training and parameters
- H3 | 5.2. Analysis of the experimental results
- H4 | 5.2.1. Client selection strategy
- H4 | 5.2.2. Model accuracy
- H4 | 5.2.3. Convergence
- H4 | 5.2.4. The influence of communication rounds on Non-IID data
- H4 | 5.2.5. Communication efficiency
- H3 | 5.3. Ablation analysis
- H4 | 5.3.1. Necessity of joint optimization
- H4 | 5.3.2. Analysis of the impact of auxiliary datasets
- H2 | 6. Conclusion

### Highlights



### Abstract

Highlights • Proposes DCCF to enhance training efficiency and robustness under Non-IID data. • Combines discrepancy metric method and adaptive compression to cut communication costs. • Adds residual accumulation compensation to controll model accuracy loss. • Fits resource-constrained edge computing, aiding federated learning in IoT. Abstract Federated Learning (FL) enables decentralized collaborative training method without compromising privacy of participants. However, in Non-Independent and Identically Distributed (Non-IID) data scenarios, it often encounters issues including delayed convergence, unstable performance, and high communication costs. Existing approaches face the following limitations: (1) client selection mechanisms often rely on predetermined trade-off strategies that lack adaptability to dynamic shifts in client contributions during training; and (2) many mainstream frameworks either adopt a sequential ”select-then-compress” paradigm, or rely on system performance metrics (e.g., computation latency, channel gain). Such designs struggle to client selection that is inconsistent with the gradient compression objective, making it difficult to balance performance and efficiency under data heterogeneity. This paper proposes a Discrepancy-Metric based Client Selection and Compression Framework (DCCF), its core innovation resides in dynamically coordinating client selection and personalized compression through a unified discrepancy metric, achieving dynamic synergistic optimization of both. Specifically, the framework first synchronously assesses the consistency between the local data distribution of each client and the global model via this discrepancy metric, then adaptively selects participating clients based on the evaluation results. This approach balances model consistency and data diversity, thereby suppressing the drift of local models. Furthermore, personalized compression ratios are assigned to each selected client using the discrepancy metric: clients with low discrepancy values are allocated high compression ratios to conserve communication bandwidth, while those with high discrepancy are assigned low compression ratios to preserve crucial gradient information. Additionally, the framework integrates a residual accumulation mechanism to alleviate compression-induced errors and enhance the stability of the training process. More importantly, instead of naively combining client selection and gradient compression, we highlight that their decisions are tightly coupled. Both theoretical analyses and experimental validations demonstrate the necessity of such joint optimization. Experimental results indicate that DCCF outperforms existing mainstream methods in terms of model accuracy, convergence speed, and communication efficiency. Particularly under the extremely Non-IID scenario of the CIFAR-10 dataset, DCCF not only reduces the communication overhead drastically to 7.9% of the baseline method but also accelerates the model conv

### Figure captions

- Fig. 1. A sketch for the impact of Non-IID data.
- Fig. 2. Overview of DCCF.
- Fig. 3. Data distribution under CIFAR-10, as α increases the data distribution becomes more similar.
- Fig. 4. Accuracy of three sets of client selection schemes on Non-IID data with MNIST dataset.
- Fig. 5. Model convergence process under CIFAR-10 dataset.
- Fig. 6. Communication rounds needed to reach target accuracy under varying heterogeneity levels on CIFAR-10.
- Fig. 7. Communication overhead of various methods for achieving target accuracy on CIFAR-10.
- Fig. 8. Ablation study on the impact of DCCF modules on model performance.
- Fig. 9. Sensitivity of DCCF to auxiliary dataset scale and distribution.
- Fig. 1. A sketch for the impact of Non-IID data.
- Fig. 2. Overview of DCCF.
- Fig. 3. Data distribution under CIFAR-10, as α increases the data distribution becomes more similar.
- Fig. 4. Accuracy of three sets of client selection schemes on Non-IID data with MNIST dataset.

### Table captions


## DARL-FL: A dual-agent reinforcement learning framework for long-term auction-based federated learning

- DOI: https://doi.org/10.1016/j.eswa.2026.133311
- PII: S0957417426022207
- Figures: 8, Tables: 0, body words: ~10452

### Outline

- H2 | 1. Introduction
- H2 | 2. Related work
- H3 | 2.1. Federated learning applications
- H3 | 2.2. Auction-based federated learning
- H2 | 3. Preliminaries
- H3 | 3.1. Forward auction-based federated learning
- H3 | 3.2. Reinforcement learning
- H2 | 4. Method
- H3 | 4.1. Buyer agent
- H3 | 4.2. Seller agent
- H3 | 4.3. Model training
- H2 | 5. Experiments
- H3 | 5.1. Experiment setup
- H3 | 5.2. Main results
- H3 | 5.3. Budget study
- H3 | 5.4. Strategy visualization
- H3 | 5.5. Agent trend study
- H3 | 5.6. Number of buyer study
- H3 | 5.7. Historical auction study
- H3 | 5.8. Ablation study
- H3 | 5.9. Effect of seller reward
- H2 | 6. Conclusion

### Highlights



### Abstract

Abstract Federated learning (FL) with the forward auction treats resource-constrained clients as buyers and resource-rich clients as sellers, using the server as auctioneer to incentivize participation. Despite its notable potential, it faces two key challenges: existing methods focus solely on buyers, overlooking the sellers in deciding whether to participate. And the decision rules typically rely on static assumptions, which hinders their adaptation under changing conditions. To address these, we propose a dynamic auction framework based on dual-agent reinforcement learning for FL, DARL-FL, in which the server deploys a buyer agent and a seller agent to jointly optimize proactive strategies on both sides. Specifically, the buyer agent can independently target specific sellers for bidding, integrating historical price trends, past model performance gains and real-time budget status to drive long-term, forward-looking bidding decisions across rounds. Meanwhile, the seller agent evaluates incoming bids against its local resource costs to decide when to offer services. Both agents continuously refine their policies through reinforcement learning with elaborately designed reward functions, guiding buyers toward rational bids while motivating sellers to participate effectively. Experimental results demonstrate that DARL-FL achieves significant performance gains across multiple datasets, showcasing its effectiveness.

### Figure captions

- Fig. 1. The framework of the forward auction and the reverse auction. In a forward auction, the server acts as the auctioneer, resource-scarce clients serve as buyers, and clients with abundant resources act as sellers to complete the trading and sharing of model parameters. Differently, in a reverse auction, the server functions as the buyer, while all clients bid as sellers to provide model update services.
- Fig. 2. The overview of DARL-FL, where the buyer agent manages bidding and seller selection, while the seller agent governs participation and winning buyer selection.
- Fig. 3. The variance between the bid and average winning bid in a buyer’s winning rounds on CIFAR-100 (𝛼=0.01 ).
- Fig. 4. The cost and minimum transaction price under a seller’s participated rounds on CIFAR-100 (𝛼=0.01 ).
- Fig. 5. Results of rewards over rounds on CIFAR-100 (𝛼=0.1 ).
- Fig. 6. Results of utility and social welfare over rounds on CIFAR-100 (𝛼=0.1 ).
- Fig. 7. Results of different number of buyers and different number of winning buyers on CIFAR-100.
- Fig. 8. Results of different historical auction rounds on CIFAR-100 with 𝛼=0.01 .
- Fig. 1. The framework of the forward auction and the reverse auction. In a forward auction, the server acts as the auctioneer, resource-scarce clients serve as buyers, and clients with abundant resources act ...
- Fig. 2. The overview of DARL-FL, where the buyer agent manages bidding and seller selection, while the seller agent governs participation and winning buyer selection.
- Fig. 3. The variance between the bid and average winning bid in a buyer’s winning rounds on CIFAR-100 (α=0.01).
- Fig. 4. The cost and minimum transaction price under a seller’s participated rounds on CIFAR-100 (α=0.01).
- Fig. 5. Results of rewards over rounds on CIFAR-100 (α=0.1).
- Fig. 6. Results of utility and social welfare over rounds on CIFAR-100 (α=0.1).

### Table captions


## Aggregate

| PII | Title | DOI | Figs | Tables | Words | H2 sections |
|---|---|---|---|---|---|---|
| S0957417425018925 | FGS-FL: Enhancing federated learning with differential priva | https://doi.org/10.1016/j.eswa.2025.128273 | 7 | 0 | 9347 | 1. Introduction / 2. Related work / 3. Preliminary / 4. Proposed scheme / 5. Theoretical analysis / 6. Experiments / 7. Discussion / 8. Conclusion |
| S0957417425041028 | FedLBW: A loss-based weighting strategy for federated learni | https://doi.org/10.1016/j.eswa.2025.130487 | 4 | 1 | 10643 | 1. Introduction / 2. Related works / 3. FedLBW: Federated learning with loss-based weighting / 4. Convergence analysis of FedLBW / 5. Experimental setup / 6. Results and discussion / 7. Conclusions and future scope |
| S0957417426001521 | FABLE: Fairness-aware branching federated learning under eve | https://doi.org/10.1016/j.eswa.2026.131238 | 13 | 0 | 32853 | 1. Introduction / 2. Related work / 3. Method: FABLE / 4. Theoretical analysis / 5. Experiments and results / 6. Ablation studies / 7. Discussion / 8. Conclusion |
| S0957417426011528 | DCCF: Dynamic co-optimizing client selection and gradient co | https://doi.org/10.1016/j.eswa.2026.132239 | 9 | 0 | 8496 | 1. Introduction / 2. Related work / 3. Problem analysis / 4. Methodology design / 5. Experiments / 6. Conclusion |
| S0957417426022207 | DARL-FL: A dual-agent reinforcement learning framework for l | https://doi.org/10.1016/j.eswa.2026.133311 | 8 | 0 | 10452 | 1. Introduction / 2. Related work / 3. Preliminaries / 4. Method / 5. Experiments / 6. Conclusion |

Section names (count over papers): introduction (5); related work (4); conclusion (4); experiments (3); theoretical analysis (2); discussion (2); preliminary (1); proposed scheme (1); related works (1); fedlbw: federated learning with loss-based weighting (1); convergence analysis of fedlbw (1); experimental setup (1); results and discussion (1); conclusions and future scope (1); method: fable (1); experiments and results (1); ablation studies (1); problem analysis (1); methodology design (1); preliminaries (1); method (1)
