# Lesson 14: Graph Neural Networks (GNN), Causal AI ও Neuro-Symbolic Reasoning — অণু, সমাজ ও কারণ-ফলাফল বোঝার পরবর্তী প্রজন্মের AI

> **Part 15: AI Math & Deep Learning (Expanded Long-Form Edition)**
> **Level:** Zero Level থেকে Frontier Relational, Causal & Hybrid AI Architecture
> **Prerequisites:** [Lesson 13 — Synthetic Data, Knowledge Distillation ও Speculative Decoding](../14-synthetic-data-distillation-and-speculative-decoding/lesson-13-synthetic-data-knowledge-distillation-and-speculative-decoding.md)
> **Audio Script:** [lesson-14-audio-script.txt](lesson-14-audio-script.txt)

---

## ১. হুক ও প্রচলিত ভুল ধারণা (Hook & Common Myths)

ধরো, তুমি একটা অসাধারণ LLM বা Deep Learning মডেল বানালে যে কোটি কোটি ডেটা দেখে শিখেছে: *"যখনই আইসক্রিম বিক্রি বাড়ে, তখনই সমুদ্রে পানিতে ডুবে যাওয়ার ঘটনা বাড়ে!"* এখন যদি ওই মডেলকে জিজ্ঞেস করা হয়—*"পানিতে ডুবে যাওয়া কমাতে কী করব?"*—একটি সাধারণ Correlation-ভিত্তিক AI বলবে: *"আইসক্রিম বিক্রি নিষিদ্ধ করো!"* হাস্যকর, তাই না? কারণ আইসক্রিম আর পানিতে ডোবা—দুটোর পেছনেই আসল কারণ (**Confounder**) হলো **গরমকাল**!

আবার ধরো, তুমি নতুন কোনো ওষুধের অণু (Molecule) আবিষ্কার করতে চাও, অথবা বিকাশ/ব্যাংকিং নেটওয়ার্কে প্রতারক চক্র ধরতে চাও, কিংবা নিশ্চিত হতে চাও যে AI-এর লেখা জটিল গাণিতিক প্রমাণটি ১০০% নির্ভুল। ছবি (2D Grid) আর টেক্সট (1D Sequence)-এর জন্য CNN আর Transformer দুর্দান্ত, কিন্তু বাস্তব পৃথিবীর বেশিরভাগ জিনিস—পরমাণুর বন্ধন, সড়ক নেটওয়ার্ক, বন্ধুত্বের জাল—কোনোটাই সরল লাইন বা বর্গাকার গ্রিড নয়; সেগুলো হলো **Graph**!

এই তিনটি বড় সীমাবদ্ধতা কাটিয়ে ওঠার জন্যই জন্ম হয়েছে আধুনিক AI-এর তিনটি শক্তিশালী স্তম্ভ: **Graph Neural Networks (GNN)**, **Causal AI**, এবং **Neuro-Symbolic Reasoning**।

### প্রচলিত ৩টি ভুল ধারণা (Common Myths):
1. **ভুল ধারণা ১:** *"ডেটা ১০০ গুণ বাড়ালেই সাধারণ Deep Learning নিজে থেকেই কারণ ও ফলাফল (Causation) বুঝে ফেলবে।"*
   - **সত্য:** শুধু পর্যবেক্ষণমূলক ডেটা (Observational Data) ১০০ কোটি গুণ বাড়ালেও **Correlation** কখনো **Causation** হয় না! কারণ বুঝতে হলে **Causal Graph (DAG)** এবং **Intervention (`do(X)`)** বুঝতে হয়।
2. **ভুল ধারণা ২:** *"সব ডেটাকেই টেবিল বা টেক্সটে লিখে Transformer-এ দিলেই সেরা ফল পাওয়া যায়।"*
   - **সত্য:** একটি রাসায়নিক অণুতে (Molecule) কোনো পরমাণুর "১ নম্বর" বা "২ নম্বর" বলে নির্দিষ্ট ক্রম নেই—অণুটাকে ঘোরালেও তা একই থাকে (**Permutation Invariance**)। GNN সরাসরি নোড ও এজের (Node & Edge) গঠন থেকেই শেখে।
3. **ভুল ধারণা ৩:** *"Neural Network আর Rule-Based Symbolic Logic একে অপরের শত্রু।"*
   - **সত্য:** বরং তারা একে অপরের পরিপূরক! মানুষের মস্তিষ্কে যেমন দ্রুত অনুমান (**System 1**) আর নিখুঁত যুক্তি (**System 2**) একসাথে কাজ করে, তেমনি **Neuro-Symbolic AI**-এ Neural Net আইডিয়া তৈরি করে আর Symbolic Solver (যেমন Python/SymPy/Lean) সেই যুক্তি ১০০% যাচাই করে!

---

## ২. একদম সহজ গল্প ও মেন্টর রিড-অ্যালাউড (ELI5 Story & Mentor Script)

মনে করো, একটা গ্রামে তিনজন দারুণ গোয়েন্দা একসাথে কাজ করে:

1. **পাড়া-প্রতিবেশী গোয়েন্দা (GNN — Message Passing):** এই গোয়েন্দা কোনো মানুষকে একা দেখে বিচার করে না। সে দেখে ওই মানুষের সাথে কারা নিয়মিত আড্ডা দেয় (Neighbors)। প্রথম রাউন্ডে প্রতিটি মানুষ তার পাশের বন্ধুদের কাছ থেকে খবর (Message) সংগ্রহ করে নিজের পরিচয় আপডেট করে। দ্বিতীয় রাউন্ডে সে তার বন্ধুর বন্ধুদের (2-hop) খবরও পেয়ে যায়! ঠিক এভাবেই **Graph Neural Network** একটি পরমাণু তার পাশের পরমাণুগুলোর সাথে কীভাবে যুক্ত, তা বুঝে ওষুধের গুণাগুণ বা প্রতারক চক্র চিনে ফেলে।
2. **"কেন ঘটল?" গোয়েন্দা (Causal AI):** এই গোয়েন্দা সবসময় জিজ্ঞেস করে—*"যদি আমি নিজে হাত দিয়ে একটা জিনিস বদলে দিই (`do`), তবে কি ফলাফল বদলাবে?"* মোরগ ডাকলে সূর্য ওঠে। সাধারণ AI ভাবে মোরগকে চুপ করালে সূর্য উঠবে না! কিন্তু **Causal AI** মোরগকে চুপ করিয়ে (`Intervention`) পরীক্ষা করে বোঝে: সূর্য ওঠা হলো কারণ, আর মোরগের ডাক হলো ফলাফল—উল্টোটা নয়!
3. **শিল্পী ও অঙ্ক-শিক্ষকের জুটি (Neuro-Symbolic AI):** ধরো একজন কল্পনাপ্রবণ শিল্পী (**Neural Network**) দ্রুত ১০টা দারুণ সেতুর নকশা এঁকে দিল, আর তার পাশে বসে থাকা কঠোর অঙ্ক-শিক্ষক (**Symbolic Verifier**) পদার্থবিজ্ঞানের সূত্র দিয়ে মেপে বলে দিল—*"এই ২টা নকশা ভেঙে পড়বে, কিন্তু ৭ নম্বর নকশাটি ১০০% গাণিতিকভাবে নিখুঁত!"* এই জুটিই হলো ভবিষ্যতের হ্যালুসিনেশন-মুক্ত AI।

> **মেন্টর রিড-অ্যালাউড:** *"প্রিয় শিক্ষার্থী, বড় ল্যাঙ্গুয়েজ মডেল (LLM) দারুণ কথা বলতে পারে, কিন্তু কেবল শব্দ অনুমান করা আর বাস্তব পৃথিবীর কারণ-ফলাফল ও গাণিতিক সত্য বোঝা এক জিনিস নয়। আজ তুমি GNN, Causal AI আর Neuro-Symbolic Reasoning শিখে AI-এর একদম রিসার্চ ফ্রন্টিয়ারে পা রাখলে!"*

---

## ৩. ফার্স্ট প্রিন্সিপলস ব্রেকডাউন ও আর্কিটেকচার (First Principles Breakdown)

1. **Graph Neural Networks (GNN) — Message Passing:**
   - একটি গ্রাফ $G = (V, E)$, যেখানে $V$ হলো নোড (যেমন পরমাণু বা ব্যাংক অ্যাকাউন্ট) এবং $E$ হলো এজ (যেমন রাসায়নিক বন্ধন বা টাকার লেনদেন)।
   - প্রতিটি লেয়ারে প্রতিটি নোড $v$ তার সব প্রতিবেশী $u \in \mathcal{N}(v)$-এর ফিচার একত্রিত (**Aggregate**: Sum/Mean/Max) করে এবং নিজের আগের অবস্থার সাথে মিশিয়ে আপডেট (**Update**) করে:
     $$h_v^{(l+1)} = \sigma\left( W_{\text{self}} h_v^{(l)} + W_{\text{neigh}} \cdot \text{AGG}\left(\{h_u^{(l)} : u \in \mathcal{N}(v)\}\right) \right)$$
   - **বাস্তব প্রয়োগ:** Google Maps-এর রিয়েল-টাইম ETA প্রেডিকশন, নতুন অ্যান্টিবায়োটিক আবিষ্কার, AlphaFold প্রোটিন স্ট্রাকচার, এবং ব্যাংক ফ্রড ডিটেকশন।
2. **Causal AI — জুডিয়া পার্লের (Judea Pearl) ৩ ধাপের মই (Ladder of Causation):**
   - **ধাপ ১ — Association ($P(Y \mid X)$):** *"আমি যদি দেখি কেউ ছাতা নিয়েছে, তবে বৃষ্টি হওয়ার সম্ভাবনা কত?"* (আজকের ৯৫% Machine Learning এই ধাপে আটকে আছে)।
   - **ধাপ ২ — Intervention ($P(Y \mid do(X))$):** *"আমি যদি জোর করে সবাইকে ছাতা দিই, তবে কি বৃষ্টি নামবে?"* (না! কারণ $do(\text{ছাতা})$ মেঘ তৈরি করে না)।
   - **ধাপ ৩ — Counterfactuals ($P(Y_x \mid X', Y')$):** *"রোগীটি ওষুধ খেয়ে সুস্থ হয়েছে; সে যদি ওষুধ না খেত, তবে কি মারা যেত?"* (বিকল্প অতীতের হিসাব)।
3. **Neuro-Symbolic AI (System 1 + System 2 হাইব্রিড):**
   - **Neural Module:** অসংগঠিত ডেটা (ছবি, বাংলা/ইংরেজি ভাষা, অডিও) থেকে প্যাটার্ন ও সম্ভাব্য সমাধান/কোড/প্রুফ স্টেপ জেনারেট করে।
   - **Symbolic Module:** নির্ভুল লজিক ইঞ্জিন, SMT Solver (`Z3`), কম্পিউটার অ্যালজেব্রা (`SymPy`), বা প্রুফ অ্যাসিস্ট্যান্ট (`Lean 4`) দিয়ে ফলাফল যাচাই করে; ভুল হলে ফিডব্যাক দিয়ে Neural Module-কে আবার চেষ্টা করায়।

```mermaid
flowchart TD
    A["Complex Real-World Problem"] --> B{"Data & Reasoning Type?"}
    B -->|"Relational / Network (Molecules, Fraud)"| C["Graph Neural Network (Message Passing)"]
    C --> D["Node & Graph Embeddings -> Predict Property"]
    B -->|"Decision / Policy (What if we change X?)"| E["Causal AI (DAG + do-Calculus)"]
    E --> F["Remove Confounders -> True Causal Effect"]
    B -->|"Strict Math / Logic / Code Verification"| G["Neuro-Symbolic Loop"]
    G --> H["Neural Generator proposes Proof / Plan"]
    H --> I["Symbolic Verifier (Lean / Z3 / SymPy) Checks"]
    I -->|"Invalid"| H
    I -->|"100% Verified"| J["Zero-Hallucination Trusted Output"]
```

---

## ৪. গভীর গণিত, কোড ও ইঞ্জিনিয়ারিং স্তর (Deep Math & Code)

### ৪.১ Python কোড: শূন্য থেকে GNN Message Passing এবং Simpson's Paradox (Causal AI)

```python
import numpy as np

# 1. From-Scratch 1-Layer Graph Convolutional Message Passing (4-node graph)
# Adjacency matrix A (who is connected to whom) + self-loops (I)
A = np.array([
    [1, 1, 0, 0],  # Node 0 connected to 1
    [1, 1, 1, 0],  # Node 1 connected to 0, 2
    [0, 1, 1, 1],  # Node 2 connected to 1, 3
    [0, 0, 1, 1],  # Node 3 connected to 2
], dtype=float)

# Normalize rows so each node takes the mean of its neighbors + itself
D_inv = np.diag(1.0 / A.sum(axis=1))
A_norm = D_inv @ A

# Initial node features (4 nodes, 2 features each: e.g., [tx_amount, account_age])
H0 = np.array([[10.0, 1.0], [90.0, 0.2], [85.0, 0.3], [12.0, 5.0]])
W = np.array([[0.5, -0.2], [0.1, 0.8]])  # Learnable weight matrix

# Message Passing + ReLU activation
H1 = np.maximum(0, A_norm @ H0 @ W)
print("Updated GNN Node Embeddings:\n", np.round(H1, 2))

# 2. Causal AI Demo: Why Naive Correlation Lies (Confounder = Disease Severity)
# Drug A given mostly to mild cases; Drug B given mostly to severe cases!
mild_A_cured, mild_A_total = 90, 100       # 90%
severe_A_cured, severe_A_total = 10, 20    # 50%

mild_B_cured, mild_B_total = 19, 20        # 95% (Better!)
severe_B_cured, severe_B_total = 60, 100   # 60% (Better!)

naive_A = (mild_A_cured + severe_A_cured) / (mild_A_total + severe_A_total)
naive_B = (mild_B_cured + severe_B_cured) / (mild_B_total + severe_B_total)
print(f"Naive Correlation -> Drug A: {naive_A:.1%}, Drug B: {naive_B:.1%} (A looks better!)")
print("Causal Truth (Stratified by Severity) -> Drug B beats Drug A in BOTH mild (95% vs 90%) & severe (60% vs 50%)!")
```

### ৪.২ তুলনামূলক বিশ্লেষণ (Comparison Table)

| AI প্যারাডাইম | কীসের ওপর কাজ করে? | সবচেয়ে বড় শক্তি | প্রধান সীমাবদ্ধতা |
| :--- | :--- | :--- | :--- |
| **Standard LLM / Transformer** | 1D টেক্সট সিকোয়েন্স | ভাষা বোঝা, সৃজনশীলতা, সাধারণ জ্ঞান | হ্যালুসিনেশন ও Correlation-কে Causation ভাবা |
| **Graph Neural Network (GNN)** | নোড ও এজের নেটওয়ার্ক | অণু, ট্রাফিক, ফ্রড রিং-এর গঠন বোঝা | অনেক লেয়ার বাড়ালে **Over-smoothing** হয় |
| **Causal AI (DAG + do-Calculus)** | কারণ-ফলাফল গ্রাফ | সঠিক নীতি ও চিকিৎসা সিদ্ধান্ত (What-If) | সঠিক Causal Graph বানাতে ডোমেইন জ্ঞান লাগে |
| **Neuro-Symbolic AI** | Neural + Formal Logic | ১০০% গাণিতিক/আইনগত যাচাইযোগ্যতা | সব বাস্তব সমস্যাকে Formal Logic-এ লেখা কঠিন |

### ৪.৩ Edge Cases & Failure Modes (ব্যর্থতার ঝুঁকি ও সমাধান)
1. **GNN Over-smoothing:** GNN-এ ২–৩টির বদলে ২০টি মেসেজ-পাসিং লেয়ার বসালে প্রতিটি নোড পুরো গ্রাফের সবার গড় মান পেয়ে একরকম হয়ে যায় (যেমন সব রং মিশিয়ে ধূসর হয়ে যাওয়া)! **সমাধান:** সাধারণত ২–৪ লেয়ার রাখা, **Residual/Skip Connections** এবং **Graph Attention (GAT)** ব্যবহার করা।
2. **Causal AI-এ Unobserved Confounder:** যদি এমন কোনো গোপন কারণ থাকে যা তোমার ডেটাতেই রেকর্ড করা হয়নি, তবে ভুল Causal প্রভাব বের হতে পারে। **সমাধান:** সম্ভব হলে **Randomized Controlled Trial (A/B Testing)** অথবা **Instrumental Variables** ব্যবহার করা।
3. **Neuro-Symbolic Specification Gap:** Symbolic Verifier-এ যদি তুমি ভুল নিয়ম লিখে দাও, তবে AI সেই ভুল নিয়ম মেনেই "১০০% যাচাইকৃত ভুল উত্তর" দেবে!

---

## ৫. গেম থিওরি ও বাস্তব দুনিয়ার লেন্স (Game Theory & World Lens)

| বাস্তব সমস্যা | গেম থিওরি ধারণা | বাস্তব কৌশল ও সমাধান |
| :--- | :--- | :--- |
| **ব্যাংক/মোবাইল ফাইন্যান্স ফ্রড রিং** | **Coalition & Network Detection** | প্রতারকরা আলাদা আলাদা সিম ও অ্যাকাউন্ট ব্যবহার করে যেন সাধারণ ফিল্টারে না পড়ে। কিন্তু GNN তাদের লেনদেনের **টপোলজি (Graph Structure)** দেখে পুরো চক্রটিকে একসাথে ধরে ফেলে। |
| **ব্যবসায় ডিসকাউন্ট বনাম বিক্রি** | **Counterfactual Payoff** | ডিসকাউন্ট দিলে বিক্রি বাড়ল—কিন্তু যারা ডিসকাউন্ট ছাড়াই কিনত, তাদের ওপর ডিসকাউন্ট দিয়ে লাভ কমল কি না? Causal AI প্রকৃত **Uplift (Incremental Gain)** হিসাব করে। |
| **হাই-স্টেকস AI সিদ্ধান্ত (বিমান/চিকিৎসা)** | **Verification Asymmetry** | সমাধান খোঁজা কঠিন (Neural Net করে), কিন্তু সমাধানটি ঠিক কি না যাচাই করা সহজ (Symbolic Verifier করে)—ঠিক NP সমস্যার মতো! |

---

## ৬. নৈতিকতা ও ধার্মিকতার নোঙর (Ethical & Moral Anchor)

কুরআনে ও ইসলামি জ্ঞানতত্ত্বে বারবার অন্ধ অনুমান (*যান্ন*) থেকে দূরে থেকে প্রকৃত কারণ ও প্রমাণ (*বুরহান*) অনুসন্ধান করতে বলা হয়েছে। সাধারণ Correlation-ভিত্তিক AI অনেক সময় সামাজিক বৈষম্য বা ভুল চিকিৎসা সিদ্ধান্তকে "প্যাটার্ন" হিসেবে শিখে নেয়। **Causal AI** এবং **Neuro-Symbolic Verification** আমাদের শেখায়—কেবল পরিসংখ্যানের কাকতালীয় মিল দেখে বিচার করা অন্যায়; প্রকৃত কারণ যাচাই করে ন্যায়বিচার ও সত্যের পথে সিদ্ধান্ত নেওয়াই প্রকৃত প্রজ্ঞা।

---

## ৭. আল্ট্রা-ক্রিয়েটিভিটি ও ক্রস-ডোমেইন সিন্থেসিস (Cross-Domain Synthesis)

- **Electronics (Circuit Netlist) + GNN:** একটি PCB সার্কিট আসলে একটি **Graph** (কম্পোনেন্টগুলো নোড, কপার ট্রেসগুলো এজ)! আধুনিক EDA টুলগুলো GNN ব্যবহার করে সার্কিট ডিজাইনের আগেই বলে দেয় কোথায় শর্ট-সার্কিট বা হিট-স্পট তৈরি হবে।
- **Agriculture + Causal AI:** হাওরের জমিতে নতুন জৈব সার দিলে ফলন বাড়ল, নাকি ওই বছর বৃষ্টি ভালো হয়েছিল বলে ফলন বাড়ল? Causal Graph আঁকলে কৃষক ও গবেষক আসল সত্যটা আলাদা করতে পারেন।

---

## ৮. শূন্য থেকে তৈরি করার চ্যালেঞ্জ (Build-from-Scratch Challenge)

### ৳০ হোম এক্সপেরিমেন্ট (Zero-Cost Experiment: "কাগজে Causal DAG ও Confounder শিকার")
কোনো কম্পিউটার ছাড়াই **০ টাকায়** খাতা-কলমে এটি করো:
1. খাতায় দুটি ঘটনা লেখো যা বাস্তবে একসাথে বাড়ে-কমে: যেমন **"ফায়ার সার্ভিসের গাড়ির সংখ্যা"** এবং **"আগুনে ক্ষয়ক্ষতির পরিমাণ"**।
2. একজন সাধারণ Correlation AI দেখবে যত বেশি ফায়ার সার্ভিসের গাড়ি আসে, ক্ষয়ক্ষতি তত বেশি হয়—অতএব ফায়ার সার্ভিস বন্ধ করো!
3. এবার খাতায় তীর চিহ্ন দিয়ে আসল **Causal DAG** আঁকো:
   - `আগুনের তীব্রতা (Confounder)` $\rightarrow$ `ফায়ার সার্ভিসের গাড়ির সংখ্যা`
   - `আগুনের তীব্রতা (Confounder)` $\rightarrow$ `ক্ষয়ক্ষতির পরিমাণ`
4. এবার নিজের দৈনন্দিন জীবনের আরও ৩টি এমন "ভুয়া Correlation" (যেমন কোচিংয়ে পড়া বনাম ভালো রেজাল্ট, অথবা দামি জুতা বনাম দৌড়ের গতি) খুঁজে বের করে তাদের আসল **Confounder** খাতায় এঁকে ফেলো!

---

## ৯. নিজেকে যাচাই করো (Self-Check Questions)

1. ছবি বা টেক্সটের চেয়ে রাসায়নিক অণু বা ব্যাংক লেনদেনের নেটওয়ার্ক বোঝার জন্য GNN কেন বেশি উপযোগী?
2. GNN-এ Message Passing বলতে কী বোঝায়, এবং খুব বেশি লেয়ার দিলে Over-smoothing কেন ঘটে?
3. জুডিয়া পার্লের Ladder of Causation-এর ৩টি ধাপ কী কী? একটি সহজ উদাহরণ দিয়ে ব্যাখ্যা করো।
4. Simpson's Paradox-এ কীভাবে সামগ্রিক গড় (Naive Correlation) এক কথা বলে, কিন্তু Confounder আলাদা করলে ঠিক উল্টো সত্য বের হয়?
5. Neuro-Symbolic AI কীভাবে LLM-এর হ্যালুসিনেশন কমাতে সাহায্য করে?

---

## ১০. মাস্টারি চেকলিস্ট (Mastery Checklist)

- [ ] GNN Message Passing কীভাবে প্রতিবেশী নোডের তথ্য একত্রিত করে তা গণিত ও Python কোডসহ বুঝেছি।
- [ ] Correlation বনাম Causation এবং `do(X)` Intervention-এর মূল পার্থক্য পরিষ্কার।
- [ ] Simpson's Paradox-এ Confounder-এর ভূমিকা হাতে-কলমে হিসাব করে দেখেছি।
- [ ] Neuro-Symbolic AI-এ Neural Generator এবং Symbolic Verifier-এর সমন্বয় বুঝেছি।
- [ ] খাতায় ৳০ Causal DAG এঁকে বাস্তব জীবনের Confounder শনাক্ত করেছি।

---

## নেভিগেশন (Navigation)

| পূর্ববর্তী অধ্যায় | মূল তালিকা | পরবর্তী অধ্যায় |
| :--- | :--- | :--- |
| [Lesson 13: Synthetic Data, Knowledge Distillation ও Speculative Decoding](../14-synthetic-data-distillation-and-speculative-decoding/lesson-13-synthetic-data-knowledge-distillation-and-speculative-decoding.md) | [Part 15 Home](../README.md) | শীঘ্রই আসছে (Lesson 15) |
