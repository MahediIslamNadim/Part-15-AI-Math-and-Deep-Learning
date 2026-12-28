# Lesson 13: Synthetic Data, Knowledge Distillation ও Speculative Decoding — বিশাল AI-এর বুদ্ধি ছোট মডেলে ঢোকানো ও ৩ গুণ দ্রুত উত্তর পাওয়ার বিজ্ঞান

> **এক লাইনের মূল কথা:** এই অধ্যায়টি শেষ করলে তুমি বুঝতে পারবে কীভাবে বিশাল "Teacher" AI মডেলের জ্ঞান ছোট ও সস্তা "Student" মডেলে ঢোকানো হয় (Knowledge Distillation), কীভাবে Model Collapse এড়িয়ে যাচাইকৃত Synthetic Data দিয়ে AI আরও বুদ্ধিমান করা হয়, এবং Speculative Decoding কীভাবে উত্তরের মান ১% না কমিয়েই LLM-এর গতি ২–৩ গুণ বাড়িয়ে দেয়।

| মেটাডেটা | বিবরণ |
| :--- | :--- |
| **Repo Part** | `Part-15-AI-Math-and-Deep-Learning` |
| **Difficulty Tier** | `Level 0: Kids -> Level 3: Engineer / PhD+` |
| **আনুমানিক সময়** | `৫৫ মিনিট পড়া + ৭০ মিনিট Build & Coding Challenge` |
| **পূর্বশর্ত (Prerequisites)** | [Lesson 06: RAG, Embeddings ও Local LLMs](../07-rag-and-local-llms/lesson-06-rag-embeddings-quantization-and-local-llms.md), [Lesson 10: Scaling Laws, MoE ও KV Cache](../11-scaling-laws-interpretability-and-inference/lesson-10-scaling-laws-moe-kv-cache-and-mechanistic-interpretability.md), [Lesson 11: Reasoning Models ও RLVR](../12-reasoning-models-test-time-compute-and-world-models/lesson-11-reasoning-models-test-time-compute-rlvr-and-world-models.md) |
| **সংশ্লিষ্ট অন্যান্য Part** | `Part-02-Thinking-Logic-Math`, `Part-04-Faith-Ethics-Character`, `Part-05-Game-Theory-and-World`, `Part-16-Applied-AI-Vision-Edge` |
| **Audio / Visual লিংক** | [Lesson 13 অডিও স্ক্রিপ্ট (Plain-Text বাংলা)](lesson-13-audio-script.txt) |

## ১. The Hook (বাস্তব ধাঁধা বা কৌতূহলের প্রশ্ন)

* **দৃশ্যপট / প্রশ্ন:** একটু ভাবো তো—একটি ৫০০ বিলিয়ন প্যারামিটারের বিশাল AI মডেল চালাতে যেখানে লাখ লাখ টাকার GPU সার্ভার লাগে, সেখানে মাত্র ৭ বা ৮ বিলিয়ন প্যারামিটারের ছোট একটি মডেল তোমার সাধারণ ল্যাপটপেই প্রায় তার কাছাকাছি মানের কোড ও গণিত করে দিচ্ছে কীভাবে? আবার বিশাল LLM-গুলো সাধারণত একটার পর একটা শব্দ (Autoregressive Token-by-Token) তৈরি করে বলে ধীর হয়, অথচ **Speculative Decoding** চালু করলেই উত্তরের একটি অক্ষরও না বদলে গতি হঠাৎ ২.৫ থেকে ৩ গুণ বেড়ে যায় কীভাবে?
* **প্রচলিত ভুল ধারণা (Common Myth):** অনেকেই ভাবেন "AI দিয়ে তৈরি ডেটা (Synthetic Data) দিয়ে আরেকটা AI ট্রেইন করলে মডেল সবসময় নষ্ট হয়ে যাবে" অথবা "দ্রুত উত্তর পেতে হলে সবসময় কম বুদ্ধিমান ছোট মডেলই ব্যবহার করতে হবে।" আসলে **Verified Synthetic Data** (যেমন কোড কম্পাইলার বা ম্যাথ প্রুভার দিয়ে যাচাই করা ডেটা) AI-কে আরও নিখুঁত করে, আর **Speculative Decoding**-এ ছোট ও বড় মডেল একসাথে কাজ করে **১০০% বড় মডেলের সমান নিখুঁত উত্তর** ৩ গুণ দ্রুত দেয়!

## ২. ELI5 ও Read-Aloud Layer (৫ বছরের শিশু ও একদম নতুনদের জন্য)

* **সহজ গল্প / উপমা (Analogy):** একজন অত্যন্ত ব্যস্ত ও জ্ঞানী প্রফেসর (**Big Target Model**) এবং তাঁর একজন চটপটে জুনিয়র অ্যাসিস্ট্যান্টের (**Small Draft Model**) কথা ভাবো!
  - **Knowledge Distillation:** প্রফেসর সারাজীবন ১০,০০০ বই পড়ে যে মূল নির্যাস শিখেছেন, তা সহজ উদাহরণ ও নোট আকারে অ্যাসিস্ট্যান্টকে শেখালেন—ফলে অ্যাসিস্ট্যান্ট অল্প সময়েই খুব স্মার্ট হয়ে গেল।
  - **Speculative Decoding:** এবার একটা চিঠি লিখতে হবে। প্রফেসর নিজে প্রতিটা শব্দ ধীরে ধীরে না লিখে অ্যাসিস্ট্যান্টকে বললেন, "তুমি ঝটপট পরের ৫টা শব্দ লিখে দাও!" অ্যাসিস্ট্যান্ট ১ সেকেন্ডে ৫টা শব্দ লিখল, আর প্রফেসর এক নজরে (Parallel Verification) ৫টা শব্দই একসাথে চেক করে বললেন "প্রথম ৪টা দারুণ হয়েছে, ৫ নম্বরটা শুধু বদলে দাও!" এতে চিঠির মান ১০০% প্রফেসরের মতোই থাকল, কিন্তু কাজটা ৩ গুণ দ্রুত শেষ হলো!
* **Mentor / Parent Read-Aloud Script:**
  > "ধরো একজন খুব ব্যস্ত শিক্ষক প্রতিটা শব্দ মুখে বলে না দিয়ে একজন ছাত্রকে বললেন একসাথে এক লাইন লিখে আনতে, তারপর শিক্ষক এক নজরে পুরো লাইনটা চেক করে ঠিক করে দিলেন। বলো তো, এতে সময় কম লাগবে না বেশি? আধুনিক AI ঠিক এই বুদ্ধিটা খাটিয়েই বিদ্যুৎগতিতে উত্তর লেখে!"

## ৩. First Principles Breakdown (গোড়া থেকে যুক্তি ও মূল কাঠামো)

আধুনিক দক্ষ AI ইঞ্জিনিয়ারিংয়ের এই ৩টি স্তম্ভ গোড়া থেকে কীভাবে কাজ করে:

1. **Knowledge Distillation (Teacher -> Student Soft Targets):**
   সাধারণ ট্রেনিংয়ে মডেলকে কেবল একটি কঠিন উত্তর ("এটা বিড়াল = 1, বাকি সব = 0", যাকে **Hard Label** বলে) শেখানো হয়। কিন্তু বিশাল **Teacher Model** জানে এই ছবিটি "৮৫% বিড়াল, ১২% বাঘের ছানা, ২% শিয়াল, ০.০০১% ট্রাক!" এই সূক্ষ্ম সম্ভাবনার বণ্টনকে বলে **Dark Knowledge (Soft Targets)**। Softmax ফাংশনে উচ্চ **Temperature ($T > 1$)** দিয়ে এই সম্ভাবনার সূক্ষ্ম পার্থক্যগুলোকে স্পষ্ট করে **Student Model**-কে শেখানো হয়—ফলে ছোট মডেলও বড় মডেলের চিন্তার ধরন আয়ত্ত করে ফেলে!
2. **Synthetic Data ও Model Collapse এড়ানোর উপায়:**
   পৃথিবীর মানুষের লেখা মানসম্মত ইন্টারনেট টেক্সট প্রায় শেষের পথে (**Data Wall**)। কিন্তু একটি AI-এর লেখা কাঁচা আউটপুট দিয়ে অন্ধভাবে আরেকটি AI ট্রেইন করলে কয়েক প্রজন্ম পরেই ডেটার বৈচিত্র্য হারিয়ে মডেল অর্থহীন কথা বলতে শুরু করে—একে **Model Collapse** বলে (যেন ফটোকপির ফটোকপি করতে করতে লেখা ঝাপসা হয়ে যাওয়া)।
   **সমাধান (Verifiable Synthetic Data):** AI দিয়ে লাখো গণিতের সমাধান বা Python কোড তৈরি করে সেগুলোকে **অবজেক্টিভ ভেরিফায়ার** (যেমন Python Interpreter, Unit Test বা Formal Proof Checker) দিয়ে পরীক্ষা করা হয়। যেগুলো ১০০% সঠিক ও পাস করে, কেবল সেই ডেটাগুলোই ট্রেনিংয়ে রাখা হয়!
3. **Speculative Decoding (Memory-Bandwidth Bottleneck ভাঙার জাদু):**
   একটি বড় LLM-এ একটি শব্দ তৈরি করতে গেলে GPU-কে তার পুরো ৭০–৪০০ বিলিয়ন ওয়েট মেমরি (HBM) থেকে পড়তে হয়—কিন্তু ১টা টোকেন প্রসেস করতে আর ৫টা টোকেন একসাথে (Parallel) প্রসেস করতে GPU-র প্রায় **একই সময়** লাগে!
   তাই Speculative Decoding-এ:
   - একটি ছোট **Draft Model** (খুব কম মেমরি লাগে) দ্রুত $K$ টি টোকেন (ধরো ৫টি) অনুমান করে।
   - বড় **Target Model** একবারের Parallel Forward Pass-এই ওই ৫টি টোকেনের সবগুলোর সম্ভাবনা যাচাই করে নেয়।
   - যে কয়টি টোকেন মিলে যায় সেগুলো গ্রহণ করে (**Rejection Sampling**), আর যেখানে অমিল হয় সেখান থেকে বড় মডেল সঠিক টোকেনটি বসিয়ে দেয়। গাণিতিকভাবে এর আউটপুট বণ্টন বড় মডেলের সাথে **১০০% অভিন্ন**!

```mermaid
flowchart LR
    PROMPT["User Prompt"] --> DRAFT["Small Draft Model (Generates K=4 Tokens Fast)"]
    DRAFT --> VERIFY["Large Target Model (Verifies All 4 Tokens in 1 Parallel Pass)"]
    VERIFY -->|"Match Accepted"| OUT["Final Lossless Output (2x-3x Faster)"]
    VERIFY -->|"Mismatch at Token i"| FIX["Target Model Corrects Token i & Repeats"]
    FIX --> DRAFT
```

## ৪. Deep Math, Science & Engineering Layer (গভীর তত্ত্ব — PhD+ মানদণ্ড)

### ক. Temperature-Scaled Softmax ও Distillation Loss
Teacher মডেলের Logits $z_i$ থেকে Temperature $T$ ব্যবহার করে Soft Probabilities তৈরি করা হয়:
$$q_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$
এবং Student মডেলের মোট Loss হলো Hard-Label Cross-Entropy এবং Teacher-Student KL Divergence-এর ওয়েটেড যোগফল:
$$\mathcal{L}_{\text{KD}} = (1 - \alpha)\,\mathcal{L}_{\text{CE}}(y, p_S) + \alpha T^2 \, D_{\text{KL}}(q_T \,\|\, q_S)$$
এখানে $T^2$ দিয়ে গুণ করা হয় যাতে উচ্চ Temperature-এ Gradient-এর মান কমে না যায়।

### খ. Speculative Decoding-এর গাণিতিক Speedup সূত্র
যদি ছোট Draft মডেলের প্রতি টোকেন অনুমানের গড় গ্রহণযোগ্যতার হার (Acceptance Rate) $\gamma \in (0, 1)$ হয়, Draft মডেল এক সাথে $K$ টি টোকেন অনুমান করে, এবং Draft মডেলের একটি ধাপের সময় বড় মডেলের সময়ের $c$ গুণ হয় ($c \ll 1$, যেমন $c = 0.05$), তবে প্রত্যাশিত স্পিডআপ:
$$\text{Expected Tokens per Step} = \frac{1 - \gamma^{K+1}}{1 - \gamma}, \qquad \text{Speedup} \approx \frac{1 - \gamma^{K+1}}{(1 - \gamma)(1 + K \cdot c)}$$
**উদাহরণ:** যদি $\gamma = 0.80$, $K = 5$, এবং $c = 0.05$ হয়:
- প্রতি ধাপে গড় গৃহীত টোকেন $\approx \frac{1 - 0.8^6}{1 - 0.8} = \frac{1 - 0.262}{0.2} = 3.69$ টোকেন!
- প্রতি ধাপের খরচ $= 1 + 5(0.05) = 1.25$।
- মোট Speedup $= \frac{3.69}{1.25} \approx \mathbf{2.95\times}$ (প্রায় ৩ গুণ দ্রুত, অথচ মান ১০০% অপরিবর্তিত!)।

### গ. দক্ষ AI কৌশলগুলোর তুলনা সারণি

| কৌশল | প্রধান লক্ষ্য | আউটপুট মানের পরিবর্তন | হার্ডওয়্যার / মেমরি প্রভাব | সেরা ব্যবহার |
| :--- | :--- | :--- | :--- | :--- |
| **Quantization (INT4/INT8)** | মেমরি (VRAM) কমানো | সামান্য কমতে পারে (১–২%) | VRAM ২–৪ গুণ কমে | লোকাল ল্যাপটপ / `ESP` Edge AI |
| **Knowledge Distillation** | ছোট মডেলকে বুদ্ধিমান বানানো | বড় মডেলের কাছাকাছি (৯০–৯৫%) | ছোট মডেল দ্রুত ও সস্তায় চলে | মোবাইল AI, ফাস্ট চ্যাট মডেল |
| **Verified Synthetic Data** | ট্রেনিং ডেটার ঘাটতি পূরণ | মান উল্লেখযোগ্যভাবে বাড়ে | অফলাইন ট্রেনিংয়ে খরচ হয় | কোডিং, গণিত ও Reasoning মডেল |
| **Speculative Decoding** | Inference গতি বাড়ানো | **০% পরিবর্তন (১০০% Lossless!)** | সামান্য বাড়তি VRAM (Draft মডেল) | প্রোডাকশন API ও লোকাল GPU সার্ভার |

### ঘ. Python সিমুলেশন: Distillation Softmax Temperature ও Speculative Decoding Speedup

```python
import math

def softmax_with_temp(logits, T=1.0):
    scaled = [z / T for z in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    s = sum(exps)
    return [e / s for e in exps]

def speculative_speedup(gamma, K, cost_ratio):
    expected_tokens = (1.0 - (gamma ** (K + 1))) / (1.0 - gamma)
    step_cost = 1.0 + K * cost_ratio
    return expected_tokens, expected_tokens / step_cost

if __name__ == "__main__":
    # ১. Teacher Logits: [Cat, TigerCub, Fox, Truck]
    teacher_logits = [6.0, 4.0, 2.0, -3.0]
    print("=== Knowledge Distillation: Softmax Temperature ===")
    for T in [1.0, 3.0]:
        probs = [round(p, 4) for p in softmax_with_temp(teacher_logits, T)]
        print(f"  T={T:.1f} -> Probs (Cat, TigerCub, Fox, Truck): {probs}")

    # ২. Speculative Decoding Speedup Analysis
    print("\n=== Speculative Decoding Speedup (cost_ratio=0.05) ===")
    for gamma in [0.50, 0.75, 0.85]:
        exp_tok, speedup = speculative_speedup(gamma, K=5, cost_ratio=0.05)
        print(f"  Accept Rate={gamma:.2f} | Avg Tokens/Pass={exp_tok:.2f} | Speedup={speedup:.2f}x")
```

### ঙ. Edge Cases ও Failure Modes (বাস্তব ইঞ্জিনিয়ারিং বিপদ)
1. **Model Collapse (হ্যালুসিনেশন ফিডব্যাক লুপ):** যাচাই (Verification) ছাড়া AI-এর তৈরি গল্প বা তথ্য দিয়েই নতুন AI ট্রেইন করলে বিরল ঘটনাগুলো মুছে যায় এবং মডেল একই ঘেঁষাঘেঁষি ভুল উত্তর দিতে থাকে।
2. **Draft-Target Vocabulary Mismatch:** Speculative Decoding-এ Draft ও Target মডেলের Tokenizer যদি আলাদা হয়, তবে টোকেন মেলানো অসম্ভব হয়ে পড়ে। তাই দুটি মডেলের একই Tokenizer ও Vocabulary থাকা আবশ্যক।
3. **Low Acceptance Rate ($\gamma < 0.3$):** অত্যন্ত সৃজনশীল বা অপ্রত্যাশিত কবিতা লেখার সময় ছোট মডেল বড় মডেলের শব্দ ঠিকমতো অনুমান করতে পারে না—তখন Speculative Decoding গতি বাড়ানোর বদলে উল্টো ধীর করে দিতে পারে!

## ৫. Game Theory & World Lens (কৌশলগত বিশ্লেষণ ও বাস্তব দুনিয়া)

| Game Theory উপাদান | এই অধ্যায়ের সাথে বাস্তব সংযোগ |
| :--- | :--- |
| **Players & Incentives** | বিশাল ক্লোজড-সোর্স AI ল্যাব (যারা শত কোটি ডলারে ফ্রন্টিয়ার Teacher মডেল বানায়) বনাম ওপেন-সোর্স ডেভেলপার ও ছোট দেশ/স্টার্টআপ। |
| **Dominant Strategy** | **Distillation + Verifiable Synthetic Data:** ছোট টিম বা বিশ্ববিদ্যালয়গুলো শত কোটি ডলার ছাড়াই ওপেন-ওয়েট Teacher মডেল ও কোড/ম্যাথ ভেরিফায়ার ব্যবহার করে নিজস্ব ডোমেইনে (যেমন বাংলা শিক্ষা বা কৃষি) সুপার-ফাস্ট ও নির্ভুল Student মডেল তৈরি করতে পারে। |
| **Red-Ocean / Exploitation Trap** | বিশাল মডেল বানানোর দৌড়ে কেবল প্যারামিটার সংখ্যা বাড়ানো, কিন্তু Inference Latency ও Token-প্রতি খরচ (Unit Economics) উপেক্ষা করা—বাস্তব ব্যবসায় ধীর ও ব্যয়বহুল মডেল টিকতে পারে না। |
| **Second-Order Effects** | Distillation-এর ফলে শক্তিশালী AI এখন কেবল ডেটাসেন্টারে বন্দী না থেকে সাধারণ ল্যাপটপ, মোবাইল ও অফলাইন স্কুল-ল্যাবেও চালানো সম্ভব হচ্ছে। |

## ৬. Ethical & Moral Anchor (ধার্মিকতা, নৈতিকতা ও চরিত্রের ভিত্তি)

* **সৃষ্টিতত্ত্ব ও বিনয়:** **Knowledge Distillation** যেন প্রকৃত শিক্ষকের আদর্শের মতো—একজন মহান শিক্ষক তাঁর সারাজীবনের কষ্টার্জিত জ্ঞান গোপন না করে সহজ ও পরিষ্কার করে ছাত্রদের মাঝে ছড়িয়ে দেন, যাতে ছাত্ররা অল্প বয়সেই অনেক দূর এগিয়ে যেতে পারে।
* **নৈতিক সীমারেখা (Red Lines):** অন্যের মালিকানাধীন (Proprietary) API-এর Terms of Service ভেঙে চুরি করে মডেল ডিস্টিল করা বা কপিরাইট লঙ্ঘন করা অনৈতিক। এর বদলে ওপেন-সোর্স লাইসেন্সপ্রাপ্ত (Apache 2.0 / MIT) Teacher মডেল ও নিজের তৈরি যাচাইকৃত Synthetic Data ব্যবহার করাই হালাল ও নৈতিক পথ।
* **আত্মমূল্যায়ন প্রশ্ন:** আমি কি অন্যের কাছ থেকে শেখা জ্ঞান নিজের নামে চালিয়ে দিই, নাকি সৎভাবে উৎস স্বীকার করে ওপেন-সোর্স নৈতিকতা মেনে কাজ করি?

## ৭. Ultra-Creativity & Cross-Domain Synthesis (জিনিয়াস সংযোগ)

* **Cross-Domain সংযোগ:** **Speculative Decoding** আর কম্পিউটার আর্কিটেকচারের **CPU Branch Prediction (Speculative Execution)** হুবহু একই ধারণা! CPU যেমন ফলাফল নিশ্চিত হওয়ার আগেই সম্ভাব্য পথ অনুমান করে এগিয়ে যায় এবং ভুল হলে রোলব্যাক করে, Speculative Decoding-ও তেমনি ছোট মডেল দিয়ে ভবিষ্যতের শব্দ অনুমান করে বড় মডেল দিয়ে একসাথে যাচাই করে নেয়!
* **"What If?" চ্যালেঞ্জ:** ধরো তুমি বাংলাদেশের শিক্ষার্থীদের জন্য একটি **অফলাইন বাংলা গণিত ও বিজ্ঞান টিউটর AI** বানাতে চাও যা ৪ জিবি র‍্যামের পুরনো ল্যাপটপে চলবে—তুমি কীভাবে একটি ওপেন-সোর্স বড় Teacher মডেল + Python SymPy ম্যাথ ভেরিফায়ার দিয়ে ১০,০০০ নির্ভুল বাংলা ধাপে-ধাপে সমাধান (Verified Synthetic Dataset) তৈরি করে একটি ৩ বিলিয়ন প্যারামিটারের Student মডেল ডিস্টিল করবে?

## ৮. Build-from-Scratch Challenge (হাতেকলমে প্রমাণ)

1. **Level 0–1 (৳০ ঘরোয়া এক্সপেরিমেন্ট — Speculative Decoding ও Model Collapse-এর হাতেকলমে প্রমাণ):**
   - **পরীক্ষা ১ (Model Collapse — কানে কানে কথা খেলা):** ৫ জন বন্ধুকে এক লাইনে দাঁড় করাও। প্রথমজন একটি জটিল বাক্য দ্বিতীয়জনের কানে বলবে, সে তৃতীয়জনকে—এভাবে ৫ম জনে পৌঁছাতেই দেখবে বাক্যটির অর্থ পুরোপুরি বিকৃত হয়ে গেছে! এটাই যাচাই ছাড়া Synthetic Data-র Model Collapse। এবার প্রতি ধাপে একজন "ভেরিফায়ার" রাখো যে মূল বাক্যের মূল শব্দগুলো ঠিক আছে কি না মিলিয়ে নেয়—দেখবে ৫ম জনেও বাক্য নিখুঁত থাকবে!
   - **পরীক্ষা ২ (Speculative Decoding):** একজন বড় ভাই/শিক্ষককে বলো একটা অনুচ্ছেদ লিখতে। প্রথমবার তিনি নিজে প্রতিটা শব্দ ধীরে ধীরে লিখবেন; দ্বিতীয়বার তুমি দ্রুত ৫টা শব্দ করে লিখে দেবে আর তিনি এক নজরে চেক করে শুধু ভুল শব্দটা ঠিক করে দেবেন। সময় মেপে দেখো!
2. **Level 2–3 (Builder / Engineer):**
   - উপরের Python কোডটি রান করো এবং `K` এর মান `1` থেকে `10` পর্যন্ত বদলে দেখো `gamma = 0.80` এবং `cost_ratio = 0.05`-এর জন্য কোন `K` মানে সর্বোচ্চ Speedup পাওয়া যায় (Optimal Draft Length)।
3. **PhD+ (Research & Invention):**
   - Leviathan et al. (2023)-এর **"Fast Inference from Transformers via Speculative Decoding"** এবং Shumailov et al. (2024, Nature)-এর **"AI models collapse when trained on recursively generated data"** পেপার দুটির মূল ফলাফল তুলনা করে ১ পৃষ্ঠার সারসংক্ষেপ লেখো।

## ৯. নিজেকে যাচাই করার প্রশ্ন (Self-Check Questions)

1. Knowledge Distillation-এ **Hard Label** (0 বা 1)-এর চেয়ে **Soft Target (Temperature $T > 1$)** ব্যবহার করলে Student মডেল বেশি ভালো শেখে কেন?
2. **Model Collapse** কী এবং **Verified Synthetic Data** কীভাবে এই সমস্যা দূর করে?
3. **Speculative Decoding** কীভাবে ছোট মডেল ব্যবহার করেও বড় মডেলের **১০০% হুবহু একই মানের** আউটপুট নিশ্চিত করে?
4. কখন Speculative Decoding ব্যবহার করলে গতি বাড়ার বদলে উল্টো কমে যেতে পারে?

## ১০. Mastery Checklist ও নেভিগেশন

- [ ] `Feynman Test` পাস করেছি (প্রফেসর ও অ্যাসিস্ট্যান্টের গল্প দিয়ে Distillation ও Speculative Decoding বোঝাতে পারি)।
- [ ] `Softmax Temperature`, `KL Divergence`, `Model Collapse` এবং `Speculative Speedup` গণিত বুঝেছি।
- [ ] `Game Theory` ও নৈতিক সীমারেখা (ওপেন-সোর্স লাইসেন্স ও সততা) বিশ্লেষণ করেছি।
- [ ] ৳০ হোম এক্সপেরিমেন্ট বা Python সিমুলেশন সম্পন্ন করেছি।

| পূর্ববর্তী অধ্যায় | মূল সূচিপত্র | পরবর্তী অধ্যায় |
| :--- | :--- | :--- |
| [Lesson 12: State-Space Models (Mamba) ও FlashAttention](../13-state-space-models-mamba-and-long-context-memory/lesson-12-state-space-models-mamba-flashattention-and-long-context.md) | [Part-00-Master-Index](https://github.com/MahediIslamNadim/Part-00-Master-Index) | `Lesson 14 (আসছে)` |
