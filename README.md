# Federated_learning
# 1. A Beginner Guide To Federated Learning

## Paper Review and Detailed Study Notes

**Paper Title:** A Beginner's Guide to Federated Learning  
**Authors:** G. Pradeep Reddy and Y. V. Pavan Kumar  
**Affiliation:** VIT-AP University  
**Published:** IEEE International Conference on Intelligent Methods, Systems, and Applications (IMSA), 2023  
**DOI:** [10.1109/IMSA58542.2023.10217383](https://doi.org/10.1109/IMSA58542.2023.10217383)

---

## 1. Introduction to Federated Learning

### What is Federated Learning?

Federated Learning (FL) is a decentralized machine learning approach that enables multiple devices or organizations to collaboratively train a shared machine learning model without sharing their raw data.

Instead of transferring all data to a central server, each client trains a model locally using its own private data. Only model updates are transmitted to the central server, where they are aggregated to improve the global model.

**Key Concept:**
- Raw data remains on local devices.
- Each client performs local model training.
- Only model updates are shared with the central server.
- The server aggregates updates to improve the global model.

### Why is Federated Learning Important?

Traditional centralized machine learning faces several challenges:

- Data privacy concerns.
- High data transfer costs.
- Limited scalability.
- Difficulty collecting data from multiple organizations.

Federated Learning addresses these challenges by enabling collaborative model training without directly sharing raw datasets.

---

## 2. Background: Artificial Intelligence

The paper briefly discusses the development and classification of Artificial Intelligence.

### Historical Background

- **1956:** Artificial Intelligence was formally introduced as a separate discipline at the Dartmouth Conference.
- **1970s:** AI experienced its first AI winter due to limited breakthroughs and reduced research funding.
- **1980s:** Machine learning revived AI research.
- **1997:** IBM's Deep Blue defeated world chess champion Garry Kasparov.
- **21st Century:** Significant progress occurred in deep learning, reinforcement learning, and neural networks.

### Three Types of Artificial Intelligence

| Type | Description | Current Status |
|---|---|---|
| ANI (Artificial Narrow Intelligence) | Performs specific predefined tasks. | Achieved |
| AGI (Artificial General Intelligence) | Aims to achieve human-like intelligence across multiple domains. | Not yet achieved |
| ASI (Artificial Superintelligence) | Would surpass human intelligence in all cognitive areas. | Theoretical |

---

## 3. Traditional Machine Learning vs Federated Learning

### Traditional Centralized Machine Learning

In traditional machine learning, data from multiple sources is collected and transferred to a central server. The machine learning model is trained using the combined dataset.

### Federated Learning

In Federated Learning, data remains on the devices where it was generated. Each client trains the model locally and sends only model updates to the central server.

### Comparison

| Feature | Traditional ML | Federated Learning |
|---|---|---|
| Architecture | Centralized | Decentralized |
| Data Location | Central server | Local devices |
| Data Transfer | Complete datasets | Model updates |
| Training | Centralized training | Distributed local training |
| Privacy | Greater data exposure | Helps preserve data privacy |
| Communication Cost | Potentially high | Reduced data transfer |
| Scalability | Can face limitations | Supports multiple clients |

### Advantages of Federated Learning

1. **Data Privacy:** Raw data remains on local devices.
2. **Reduced Communication Cost:** Only model updates are transmitted instead of complete datasets.
3. **Scalability:** Multiple devices or organizations can participate in collaborative training.

---

## 4. Types of Federated Learning

The paper classifies Federated Learning into three major types based on data partitioning:

1. Horizontal Federated Learning.
2. Vertical Federated Learning.
3. Federated Transfer Learning.

### 4.1 Horizontal Federated Learning (HFL)

**Definition:**

Horizontal Federated Learning occurs when multiple clients have the same features but different data instances.

**Key Characteristics:**
- Same features.
- Different samples.
- Data is partitioned horizontally.

**Example:**

Consider two banks that maintain customer information.

| Bank A | Bank B |
|---|---|
| Age | Age |
| Income | Income |
| Marital Status | Marital Status |
| Customers 001–003 | Customers 004–006 |

Both banks have the same features but different customers.

Therefore, this scenario represents Horizontal Federated Learning.

### 4.2 Vertical Federated Learning (VFL)

**Definition:**

Vertical Federated Learning occurs when multiple clients have different features but share the same data instances.

**Key Characteristics:**
- Different features.
- Same samples.
- Data is partitioned vertically.

**Example:**

Consider two healthcare providers maintaining information about the same patients.

| Hospital A | Hospital B |
|---|---|
| Blood Pressure | Body Mass Index |
| Cholesterol | Body Fat Percentage |
| Heart Rate | Other Features |

Both hospitals have information about the same patients, but their features are different.

Therefore, this scenario represents Vertical Federated Learning.

### 4.3 Federated Transfer Learning (FTL)

**Definition:**

Federated Transfer Learning involves transferring a pre-trained model from a source domain to a target domain where data is distributed among multiple clients.

**Key Characteristics:**
- A model is initially trained in a source domain.
- The pre-trained model is transferred to a target domain.
- The model is fine-tuned using target-domain data.
- It is useful when the source domain contains substantial data and knowledge.

**Example:**

1. Train an image classification model using a large general image dataset.
2. Transfer the pre-trained model to a medical image classification task.
3. Fine-tune the model using distributed medical image data.
4. Preserve the privacy of the local datasets.

### Comparison of FL Types

| Type | Features | Samples |
|---|---|---|
| Horizontal FL | Same | Different |
| Vertical FL | Different | Same |
| Federated Transfer Learning | Depends on domains | Depends on domains |

**Important:** The paper provides a simplified explanation of Federated Transfer Learning. Other literature commonly describes FTL in scenarios where both feature spaces and sample spaces differ, with limited overlap.

---

## 5. Federated Averaging (FedAvg)

Federated Averaging (FedAvg) is a popular algorithm used to aggregate model updates from multiple clients.

It allows individual clients to train models locally while sending only their updated model parameters to the central server.

The server combines these updates using a weighted average to improve the shared global model.

### How Does FedAvg Work?

The paper describes the following six steps:

**Step 1: Initialize the Global Model**

The central server initializes a generic machine learning model.

**Step 2: Distribute the Initial Model**

The server distributes the initial global model to selected client devices.

**Step 3: Local Training**

Each client trains the received model using its private local dataset.

The clients use Stochastic Gradient Descent (SGD) as the optimization algorithm.

**Step 4: Transmit Model Updates**

After local training, clients send their model updates to the central server.

**Step 5: Aggregate Model Updates**

The server applies the Federated Averaging algorithm to combine the received updates using a weighted average.

**Step 6: Repeat Communication Rounds**

The process continues for a specific number of communication rounds until the model reaches an acceptable level of convergence.

### FedAvg Workflow

```text
          Initialize Global Model
                   |
                   v
          Distribute Global Model
                   |
          +--------+--------+
          |        |        |
          v        v        v
       Client 1 Client 2 Client N
          |        |        |
          v        v        v
       Local    Local    Local
      Training Training Training
          |        |        |
          v        v        v
       Model    Model    Model
       Update   Update   Update
          |        |        |
          +--------+--------+
                   |
                   v
          Server Aggregation
                   |
                   v
             FedAvg
                   |
                   v
          Update Global Model
                   |
                   v
          Next Communication
                Round
```

### Mathematical Representation of FedAvg

The weighted averaging operation can be represented as:

\[
w_{t+1}=\sum_{k=1}^{K}\frac{n_k}{n}w_{t+1}^{k}
\]

Where:

- \(K\) = Number of participating clients.
- \(n_k\) = Number of training samples at client \(k\).
- \(n\) = Total number of training samples.
- \(w_{t+1}^{k}\) = Updated model weights of client \(k\).
- \(w_{t+1}\) = Aggregated global model weights.

**Note:** This mathematical representation is from the original FedAvg formulation by McMahan et al. The beginner's guide describes weighted averaging and provides pseudocode rather than explicitly presenting this equation.

### Important Components of FedAvg

| Component | Description |
|---|---|
| Global Model | Shared model maintained by the server |
| Local Model | Model trained independently by each client |
| SGD | Optimization algorithm used for local training |
| Model Updates | Changes in model parameters after local training |
| Aggregation | Combining updates from multiple clients |
| Communication Round | One cycle of client-server model exchange |
| Convergence | Reaching an acceptable training state |

---

## 6. Applications of Federated Learning

The paper discusses eight major application areas.

### 6.1 Gboard

Google's Gboard uses Federated Learning to improve predictive text.

- Learns from users' typing patterns.
- Performs training using local user data.
- Improves personalized text predictions.
- Avoids transmitting raw typing data to the server.

### 6.2 Healthcare

Federated Learning supports collaborative healthcare model development while keeping patient data private.

Applications include:
- Medical image analysis.
- Disease diagnosis.
- Drug discovery.
- Personalized treatment planning.

### 6.3 Smart Retail

Retail organizations can analyze customer behavior across multiple locations without exchanging raw customer datasets.

Applications include:
- Customer behavior analysis.
- Inventory management.
- Customer preference prediction.
- Improving shopping experiences.

### 6.4 Finance

Financial institutions can collaboratively improve machine learning models.

Applications include:
- Fraud detection.
- Credit scoring.
- Risk management.
- Investment strategy improvement.
- Insurance risk modeling.

### 6.5 Autonomous Vehicles

Different autonomous vehicles can collaboratively learn from their driving experiences.

Applications include:
- Road condition recognition.
- Obstacle detection.
- Sharing model improvements.
- Improving autonomous driving systems.

### 6.6 Smart Grids

Federated Learning can process information from smart meters, sensors, and other distributed devices.

Benefits include:
- Reduced data transmission.
- Lower network congestion.
- Improved energy management.
- Distributed data analysis.

### 6.7 Agriculture

Federated Learning can use data collected from agricultural sensors and distributed farming systems.

Applications include:
- Irrigation prediction.
- Fertilization planning.
- Harvest timing.
- Crop yield prediction.
- Animal health monitoring.

### 6.8 Industrial Automation

Federated Learning can train models using data from industrial machines and factory sensors.

Applications include:
- Equipment failure prediction.
- Production optimization.
- Predictive maintenance.
- Protecting confidential industrial information.

### Summary of Applications

| Application | Main Purpose |
|---|---|
| Gboard | Predictive text |
| Healthcare | Disease diagnosis and medical image analysis |
| Smart Retail | Customer behavior analysis |
| Finance | Fraud detection and credit scoring |
| Autonomous Vehicles | Collaborative driving intelligence |
| Smart Grids | Energy management |
| Agriculture | Crop and farming predictions |
| Industrial Automation | Equipment failure prediction |

---

## 7. Research Directions in Federated Learning

The paper identifies five important research directions that require further investigation.

### 7.1 Optimization

**Problem:**

Data is distributed across multiple devices, and the data distributions may differ between clients.

This creates challenges in model optimization and performance.

A major issue is Non-IID data.

**Non-IID Data:**

Non-IID means that data distributions are not identical across different clients.

For example:
- Client A contains mostly images of cats.
- Client B contains mostly images of dogs.
- Client C contains different types of animals.

As a result, the clients may produce different model updates.

**Research Directions:**
- Federated optimization algorithms.
- Non-IID data handling.
- Improved model convergence.
- Decentralized optimization techniques.

### 7.2 Communication

**Problem:**

Federated Learning requires communication between clients and the central server during training.

Communication becomes a bottleneck when:
- The model is large.
- The number of clients increases.
- Network connections are slow or unreliable.
- Model updates require significant bandwidth.

**Research Directions:**
- Model update compression.
- Reducing communication frequency.
- Asynchronous training.
- Periodic synchronization.

### 7.3 Data Quality

**Problem:**

Data collected from different clients may contain errors, missing values, or biases.

Poor-quality data can negatively affect model performance.

**Research Directions:**
- Distributed data cleaning.
- Data standardization.
- Error correction.
- Bias reduction.
- Improving data quality across different clients.

### 7.4 Incentive Mechanism

**Problem:**

Data owners may be unwilling to participate in collaborative learning without appropriate incentives.

Clients contribute their data, computational resources, and communication costs.

**Research Directions:**
- Economic incentive mechanisms.
- Game-theoretic approaches.
- Fair reward distribution.
- Contribution-based rewards.
- Reducing participation costs.

### 7.5 Computational Heterogeneity

**Problem:**

Different clients have different computational capabilities.

For example:
- Client A has a powerful GPU.
- Client B uses a CPU.
- Client C has limited processing resources.

This can cause slower training and reduce overall system efficiency.

**Research Directions:**
- Adaptive scheduling.
- Resource allocation.
- Device-aware training.
- Efficient task distribution.
- Balancing computational resources.

### Summary of Research Directions

| Research Area | Main Challenge | Possible Research Direction |
|---|---|---|
| Optimization | Non-IID data | Federated optimization algorithms |
| Communication | High communication overhead | Compression and asynchronous training |
| Data Quality | Errors and biases | Distributed data cleaning |
| Incentive Mechanism | Lack of participant motivation | Economic and game-theoretic rewards |
| Computational Heterogeneity | Different device capabilities | Adaptive scheduling |

---

## 8. Important Technical Terminologies

| Term | Meaning |
|---|---|
| Federated Learning | Collaborative decentralized machine learning |
| Client | A participating device or organization |
| Server | Central coordinator for global model updates |
| Global Model | Shared model developed through aggregation |
| Local Model | Model trained using a client's local data |
| Model Update | Changes in model parameters after training |
| Aggregation | Combining model updates from different clients |
| FedAvg | Federated Averaging algorithm |
| SGD | Stochastic Gradient Descent |
| Non-IID | Non-identically distributed data |
| Communication Round | One cycle of model exchange |
| Convergence | Reaching an acceptable training state |
| Fine-tuning | Adapting a pre-trained model to a new task |
| Computational Heterogeneity | Differences in computing capabilities across clients |

---

## 9. Privacy Considerations

Federated Learning helps preserve privacy by keeping raw data on local devices rather than transferring it to a central server.

However, keeping raw data local does not guarantee complete privacy.

Model updates may still reveal information about local training data under certain conditions.

Additional privacy-preserving techniques include:

- Differential Privacy.
- Secure Aggregation.
- Encryption-based protection.

**Important:** These techniques are additional background concepts. The paper does not discuss them in detail.

---

## 10. Critical Analysis of the Paper

### Strengths

1. Provides a beginner-friendly introduction to Federated Learning.
2. Explains three major types of Federated Learning.
3. Describes the FedAvg algorithm and its workflow.
4. Presents practical applications across different industries.
5. Identifies five important future research directions.

### Limitations

1. The paper is primarily an introductory overview.
2. It does not present new experimental results.
3. It does not provide performance comparisons between different FL algorithms.
4. The privacy risks associated with model updates are not discussed in detail.
5. Advanced privacy-preserving techniques are outside its main scope.

### Research Opportunities

Based on the challenges discussed in the paper, potential research topics include:

- Improving Federated Learning under Non-IID data.
- Reducing communication overhead in FL.
- Developing efficient aggregation algorithms.
- Improving client selection and scheduling.
- Enhancing privacy protection in collaborative learning.

# 2.Communication-Efficient Learning of Deep Networks from Decentralized Data
# A simple video presentation what I can  understand after cloning this project: https://youtu.be/2dOg6l92Q1o

**Authors:** H. Brendan McMahan, Eider Moore, Daniel Ramage, Seth Hampson, Blaise Agüera y Arcas  
**Organization:** Google  
**Published:** AISTATS 2017

This paper introduced **Federated Averaging (FedAvg)**, one of the foundational algorithms in Federated Learning. It demonstrates how deep learning models can be trained collaboratively using decentralized data while reducing communication between clients and the central server.

---

## 1. Core Idea

Mobile devices contain valuable user data, which is often private, large, or both. Instead of transferring raw data to a central server, each device trains a model locally and sends its model updates to the server.

The server then aggregates the updates to create a global model.

This approach is known as **Federated Learning (FL)**.

### Main Contributions

1. Identified decentralized mobile data training as an important machine learning research problem.
2. Proposed the **FederatedAveraging (FedAvg)** algorithm.
3. Evaluated the algorithm under different data distributions, including unbalanced and non-IID settings.

## 2. When Federated Learning Is a Good Fit

Federated Learning is particularly useful when:

- Real-world device data is better than proxy data available in centralized data centers.
- Data is sensitive, private, or too large to transfer.
- Labels can be generated naturally through user activities.

**Examples:**
- Image classification.
- Next-word prediction.
- Language modeling.
- Learning from user-generated text and images.

## 3. Privacy in Federated Learning

Federated Learning improves data privacy by keeping raw data on local devices.

### Privacy Benefits

- Raw training data remains on the client device.
- Only model updates are transmitted to the server.
- Updates can be sent without identifying metadata.
- Updates generally contain less information than the original dataset.

### Privacy Limitations

- Model updates can still leak sensitive information.
- Federated Learning does not automatically guarantee privacy.
- Some level of trust in the central server may still be required.

**Important:** Federated Learning is a privacy-enhancing approach, not a complete privacy guarantee.

## 4. Federated Optimization

Federated Learning introduces several optimization challenges.

| Property | Meaning |
|---|---|
| Non-IID Data | Different clients have different data distributions. |
| Unbalanced Data | Some clients have significantly more data than others. |
| Massively Distributed | The number of clients can be extremely large. |
| Limited Communication | Devices may be offline or connected through slow and costly networks. |

### Key Insight

In traditional centralized machine learning, computation is often the primary cost.

In Federated Learning, communication between clients and the server is a major bottleneck.

Therefore, the main objective is to:

- Perform more computation locally.
- Reduce communication rounds.
- Minimize the amount of data transferred between clients and the server.

### Mathematical Objective

The global optimization objective is:

\[
f(w)=\sum_{k=1}^{K}\frac{n_k}{n}F_k(w)
\]

Where:

\[
F_k(w)=\frac{1}{n_k}\sum_{i\in P_k}f_i(w)
\]

**Definitions:**

- \(K\): Total number of clients.
- \(P_k\): Local dataset of client \(k\).
- \(n_k\): Number of training examples on client \(k\).
- \(n\): Total number of training examples across all clients.
- \(F_k(w)\): Local objective function of client \(k\).
- \(f(w)\): Global objective function.

## 5. Federated Learning Algorithms

The paper discusses two important algorithms: FedSGD and FedAvg.

### 5.1 FedSGD (Baseline Algorithm)

In FedSGD:

1. The server sends the current global model to selected clients.
2. Each client calculates gradients using its local dataset.
3. Clients send their gradients to the server.
4. The server calculates a weighted average of the gradients.
5. The global model is updated.

FedSGD generally requires frequent communication between clients and the server.

### 5.2 FedAvg (Proposed Algorithm)

Federated Averaging improves communication efficiency by allowing clients to perform multiple local training steps before sending their models back to the server.

**Main Parameters:**

| Parameter | Meaning |
|---|---|
| C | Fraction of clients selected in each communication round. |
| E | Number of local training epochs. |
| B | Local mini-batch size. |
| η (Eta) | Learning rate. |

### FedAvg Workflow

1. The server selects a group of random clients.
2. The server distributes the current global model to the selected clients.
3. Each client trains the model locally for E epochs using batch size B.
4. Each client sends its updated model parameters to the server.
5. The server calculates a weighted average of the received models.
6. The aggregated model becomes the new global model.
7. The process repeats for multiple communication rounds.

### Expected Local Updates

\[
u=\frac{En}{KB}
\]

Where:
- E = Local epochs.
- n = Total number of training examples.
- K = Number of clients.
- B = Mini-batch size.

### Relationship Between FedSGD and FedAvg

FedSGD is a special case of FedAvg when:

\[
E=1,\qquad B=\infty
\]

Here, each client processes its entire local dataset in one batch.

## 6. Why Model Averaging Works

The authors investigated the effectiveness of model averaging.

Their experiments showed:

- Averaging models trained from different random initializations produced poor results.
- Averaging models that started from the same initialization produced better results.
- The averaged model sometimes achieved lower loss than either individual model.

FedAvg uses a shared global model as the starting point for every communication round.

This shared initialization helps make model averaging effective.

## 7. Experimental Setup

The authors evaluated FedAvg using multiple datasets and neural network architectures.

| Dataset / Task | Model | Parameters | Data Distribution |
|---|---|---:|---|
| MNIST | 2NN (Two Hidden Layers) | 199,210 | IID and Non-IID, 100 clients |
| MNIST | CNN | 1,663,370 | IID and Non-IID, 100 clients |
| Shakespeare (Next Character Prediction) | 2-Layer LSTM | 866,578 | 1,146 speaking roles |
| CIFAR-10 | CNN | Approximately 1 million | IID, 100 clients |
| Social Network Posts (Next Word Prediction) | LSTM | 4,950,544 | Over 500,000 authors |

### Non-IID MNIST Data Distribution

The researchers created an intentionally extreme non-IID MNIST dataset.

Most clients received examples from only two different digit classes.

This experiment helped evaluate how well Federated Learning performs when clients have significantly different local data distributions.

## 8. Experimental Results

### 8.1 Effect of Increasing Client Participation (C)

The experiments showed:

- With full-batch training, increasing the number of participating clients provided only a small improvement.
- With mini-batch size B = 10, increasing client participation improved performance significantly.
- The improvement was particularly noticeable in non-IID settings.
- The authors used C = 0.1 in most subsequent experiments as a practical balance.

### 8.2 Effect of Local Computation (E and B)

The following table shows the communication rounds required to reach specific target accuracies.

| Task | FedSGD | Best FedAvg | Speedup |
|---|---:|---:|---:|
| MNIST CNN, IID (99%) | 626 | 18 | 34.8× |
| MNIST CNN, Non-IID (99%) | 483 | 173 | 2.8× |
| Shakespeare, IID (54%) | 2,488 | 192 | 13× |
| Shakespeare, Non-IID (54%) | 3,906 | 41 | 95.3× |

**Key Observations:**

- FedAvg significantly reduced communication rounds in most experiments.
- Shakespeare showed particularly strong improvements in the non-IID setting.
- Non-IID MNIST showed a smaller speedup than IID MNIST.
- Some FedAvg configurations performed worse than FedSGD.

For example, on non-IID MNIST, E = 5 and B = ∞ required 1,000 rounds, compared with 483 rounds for FedSGD.

The authors suggested that model averaging may also act as a form of regularization, potentially contributing to higher final accuracy.

### 8.3 Effect of Excessive Local Training

Increasing local training does not always improve performance.

The experiments showed that:

- Very large values of E caused the Shakespeare model to plateau or diverge.
- Excessive local training can negatively affect global convergence.
- Reducing local computation during later communication rounds may help.
- The MNIST CNN did not show this problem significantly.

**Key Lesson:** More local computation is not always better. The number of local training steps must be carefully selected.

### 8.4 CIFAR-10 Experimental Results

The following table compares the number of rounds required to reach different accuracy levels.

| Method | 80% Accuracy | 82% Accuracy | 85% Accuracy |
|---|---:|---:|---:|
| Standard SGD | 18,000 | 31,000 | 99,000 |
| FedSGD | 3,750 | 6,600 | Not Reached |
| FedAvg | 280 | 630 | 2,000 |

**Observation:** FedAvg required substantially fewer communication rounds than both Standard SGD and FedSGD.

### 8.5 Large-Scale Next-Word Prediction

For the large-scale next-word prediction experiment:

- FedSGD required 820 communication rounds to reach 10.5% accuracy.
- FedAvg required only 35 communication rounds.

This represents approximately a **23× reduction in communication rounds**.

## 9. Conclusion and Future Work

The paper demonstrated that Federated Averaging can train effective deep learning models using decentralized datasets while significantly reducing communication costs.

### Main Conclusions

1. FedAvg reduces communication rounds compared with FedSGD.
2. Multiple local training steps improve communication efficiency.
3. FedAvg performs well across different neural network architectures and datasets.
4. Non-IID data remains a significant challenge.
5. Excessive local training can negatively affect convergence.

### Future Research Directions

The authors identified several opportunities for improving Federated Learning:

- Differential Privacy: Adding stronger privacy protection during model training.
- Secure Multi-Party Computation: Protecting model updates during aggregation.
- Communication Efficiency: Further reducing communication costs.
- Better Optimization: Improving performance with non-IID and unbalanced datasets.

## 10. Critical Analysis and Limitations

The following points represent a critical assessment of the paper.

### 10.1 Lack of Strong Convergence Guarantees

The paper mainly provides experimental evidence of FedAvg's effectiveness. It does not establish a general convergence guarantee for every practical setting.

### 10.2 Simplified Experimental Environment

Some real-world challenges are not fully represented, including:

- Client dropouts.
- Corrupted model updates.
- Changing client data distributions.
- Unreliable network connections.

### 10.3 Learning Rate Tuning

The authors extensively tuned learning rates and other hyperparameters. This may make the reported performance difficult to reproduce under different configurations.

### 10.4 Non-IID Data Challenges

FedAvg performs less consistently when client datasets have significantly different distributions.

For example, the speedup on non-IID MNIST was much smaller than on IID MNIST.

### 10.5 Algorithm Notation

Algorithm 1 presents an aggregation expression involving all K clients, although only a subset of m clients is selected in each round.

In practical implementations, aggregation weights are normalized over the participating clients.

---

## 11. Important Terms to Remember

| Term | Explanation |
|---|---|
| Federated Learning | Collaborative machine learning using decentralized data. |
| FedAvg | Federated Averaging algorithm. |
| FedSGD | Federated Stochastic Gradient Descent. |
| Client | A participating device or data holder. |
| Server | Central coordinator that aggregates model updates. |
| Global Model | The shared model maintained by the server. |
| Local Training | Training performed on individual clients. |
| Model Aggregation | Combining local model updates into a global model. |
| IID | Independent and identically distributed data. |
| Non-IID | Data that does not follow the same distribution across clients. |
| Communication Round | One cycle of model distribution, local training, and aggregation. |
| Differential Privacy | A mathematical approach to limiting information leakage. |
| Secure Aggregation | A technique for protecting individual client updates during aggregation. |

## 12. Overall Research Significance

This paper established **FedAvg as a foundational algorithm in Federated Learning**.

Its main contribution is demonstrating that clients can perform multiple local training steps and share model updates instead of repeatedly communicating gradients after every step.

This approach significantly reduces communication requirements and makes decentralized deep learning more practical.

**My Key Takeaway:** The most important idea I learned from this paper is that Federated Learning improves communication efficiency by shifting more computation to local clients while keeping raw training data decentralized.

---


