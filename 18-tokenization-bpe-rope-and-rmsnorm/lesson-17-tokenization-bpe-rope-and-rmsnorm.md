# Lesson 17: Tokenization (BPE), Positional Encoding (RoPE) ও Normalization (LayerNorm / RMSNorm) — AI কীভাবে বাংলা-ইংরেজি অক্ষরকে সংখ্যায় বদলে শব্দের ক্রম মনে রাখে?

> **এক লাইনের মূল কথা:** এই অধ্যায়টি শেষ করলে আপনি বুঝবেন কীভাবে `Byte Pair Encoding (BPE)` যেকোনো ভাষার লেখাকে সংখ্যায় (Tokens) রূপান্তর করে, কীভাবে `Rotary Positional Embedding (RoPE)` কোণ ঘুরিয়ে শব্দের অবস্থান মনে রাখে, এবং কীভাবে `RMSNorm` গভীর Neural Network-এর গণনাকে স্থিতিশীল ও দ্রুত রাখে।

| মেটাডেটা | বিবরণ |
| :--- | :--- |
| **Repo Part** | `Part-15-AI-Math-and-Deep-Learning` |
| **Difficulty Tier** | `Level 0: Kids → Level 3: Engineer / PhD+` |
| **আনুমানিক সময়** | `৫৫ মিনিট পড়া + ৭৫ মিনিট Build Challenge` |
| **পূর্বশর্ত (Prerequisites)** | [Lesson 04: Overfitting ও Attention](../05-generalization-and-transformers/lesson-04-overfitting-underfitting-and-how-llms-predict-words.md), [Lesson 12: FlashAttention ও Long-Context](../13-state-space-models-mamba-and-long-context-memory/lesson-12-state-space-models-mamba-flashattention-and-long-context.md) |
| **সংশ্লিষ্ট অন্যান্য Part** | `Part-12-Programming-and-Algorithms`, `Part-02-Math-First-Principles`, `Part-16-Applied-AI-Vision-Edge` |
| **Audio / Visual লিংক** | [অডিও স্ক্রিপ্ট (Plain-Text Bengali Audio)](lesson-17-audio-script.txt) |

## ১. The Hook (বাস্তব ধাঁধা বা কৌতূহলের প্রশ্ন)

* **দৃশ্যপট / প্রশ্ন:** আমরা জানি কম্পিউটার বা AI আসলে "কুকুর", "বাঘ" বা "আমি ভাত খাই" কিছুই চেনে না—সে শুধু সংখ্যা আর ম্যাট্রিক্স গুণ করতে পারে। এখন দুটি অদ্ভুত ধাঁধা ভাবুন:
  ১. **"বাঘ মানুষকে খেয়েছে"** আর **"মানুষ বাঘকে খেয়েছে"**—দুটি বাক্যেই ঠিক একই শব্দ আছে! কিন্তু Transformer-এর Self-Attention সব শব্দ একসাথে দেখে; তাহলে AI কীভাবে বোঝে কে কাকে খেয়েছে?
  ২. একই কথা ইংরেজিতে লিখলে যেখানে মাত্র ১০টি টোকেন খরচ হয়, বাংলায় লিখলে অনেক AI মডেলে ৩০–৪০টি টোকেন খরচ হয় এবং AI "strawberry" শব্দে কয়টি `r` আছে তা গুনতে গিয়ে মাঝে মাঝে ভুল করে কেন?
* **প্রচলিত ভুল ধারণা (Common Myth):** অনেকেই ভাবেন AI মানুষের মতো প্রতিটি অক্ষর (`s-t-r-a-w-b-e-r-r-y`) আলাদা আলাদা দেখে পড়ে, অথবা প্রতিটি পুরো শব্দকে একটি করে সংখ্যা দেয়। আসলে আধুনিক LLM দুটোর কোনোটিই করে না—এটি শব্দকে **Subword Token** নামের ছোট ছোট টুকরোয় ভাঙে! তাই "strawberry" হয়তো `["str", "aw", "berry"]` হয়ে যায়, আর AI অক্ষরের বদলে শুধু ৩টি টোকেন আইডি দেখে।

## ২. ELI5 ও Read-Aloud Layer (৫ বছরের শিশু ও একদম নতুনদের জন্য)

* **সহজ গল্প / উপমা (Analogy):** ধরুন আপনার কাছে বিশাল এক বাক্স **লেগো ব্লক (Lego Blocks)** আছে। আপনি যদি প্রতিটি খেলনার জন্য আলাদা ছাঁচ বানান (Word-level), তবে কোটি কোটি ছাঁচ লাগবে। আবার যদি শুধু ১×১ ক্ষুদ্র দানা দিয়ে বানান (Character-level), তবে একটি বাড়ি বানাতেই হাজার হাজার ধাপ লাগবে। এর মাঝামাঝি বুদ্ধিমান উপায় হলো যে টুকরোগুলো বারবার একসাথে লাগে সেগুলোকে জোড়া দিয়ে মাঝারি ব্লক বানানো—এটাই হলো **BPE Tokenization**। এবার সেই ব্লকগুলো টেবিলের ওপর সাজালে কোনটা প্রথম আর কোনটা দ্বিতীয় তা বোঝাতে প্রতিটি ব্লকের ওপর একটি ছোট্ট **ঘড়ির কাঁটা (Clock Hand)** লাগিয়ে দেওয়া হলো—প্রথম ব্লকের কাঁটা ১টায়, দ্বিতীয়টার ২টায়, তৃতীয়টার ৩টায়। দুটি ব্লকের কাঁটার মধ্যকার কোণ দেখলেই বোঝা যায় তারা কত দূরে আছে! এটাই হলো **RoPE (Rotary Positional Embedding)**। আর সব ব্লকের ওজন যেন হঠাৎ পাহাড়সম ভারী বা পালকের মতো হালকা না হয়ে যায়, সেজন্য প্রতিটি তলায় একটি **দাঁড়িপাল্লা (RMSNorm)** সব সংখ্যাকে ভারসাম্যে রাখে।
* **Mentor / Parent Read-Aloud Script:**
  > "তুমি কি খেয়াল করেছ, 'মাছ বিড়াল খেয়েছে' আর 'বিড়াল মাছ খেয়েছে'—দুটো বাক্যে ঠিক একই শব্দ থাকলেও মানে একদম উল্টো হয়ে যায়? কম্পিউটার যদি শুধু শব্দের নাম জানে কিন্তু কোনটা আগে আর কোনটা পরে তা না জানে, তাহলে সে কীভাবে বুঝবে কোন গল্পটা সত্যি?"

## ৩. First Principles Breakdown (গোড়া থেকে যুক্তি ও মূল কাঠামো)

1. **মৌলিক নিয়ম ১ (BPE — Byte Pair Encoding):** শূন্য থেকে শুরু করলে প্রতিটি অক্ষর বা UTF-8 বাইট একটি করে টোকেন। এরপর পুরো ডেটাসেটে পাশাপাশি সবচেয়ে বেশিবার আসা দুটি টোকেনকে জোড়া দিয়ে একটি নতুন টোকেন বানানো হয়। এই প্রক্রিয়া ৫০,০০০ থেকে ১,২৮,০০০ বার চালালে সাধারণ শব্দগুলো (যেমন `"ing"`, `"the"`, `"কর"`) এক টোকেনে চলে আসে, আর অজানা নতুন শব্দগুলোও পরিচিত টুকরো দিয়ে লেখা যায় (কখনো `<UNK>` এরর হয় না)। বাংলা ডেটা ট্রেনিংয়ে কম থাকলে বাংলা অক্ষরগুলো একত্রিত হতে পারে না—ফলে **Token Fertility** (প্রতি শব্দে টোকেন সংখ্যা) বেড়ে যায়।
2. **মৌলিক নিয়ম ২ (RoPE — ঘূর্ণনের মাধ্যমে আপেক্ষিক অবস্থান):** প্রথম দিকের Transformer-এ শব্দের ভেক্টরের সাথে সাইন-কোসাইন সংখ্যা যোগ করা হতো। কিন্তু আধুনিক মডেল (Llama, Gemma, Qwen) ব্যবহার করে **RoPE**। এটি Attention-এর Query ($q$) ও Key ($k$) ভেক্টরের প্রতিটি জোড়া ডাইমেনশনকে অবস্থানের ($m$) সমানুপাতিক কোণে ($m\theta$) ঘুরিয়ে দেয়। জাদু হলো: দুটি ঘোরানো ভেক্টরের ডট প্রোডাক্ট $(\mathbf{R}_m q)^T (\mathbf{R}_n k) = q^T \mathbf{R}_{n-m} k$—অর্থাৎ Attention স্বয়ংক্রিয়ভাবে দুই শব্দের **আপেক্ষিক দূরত্ব $(n - m)$** জেনে যায়!
3. **মৌলিক নিয়ম ৩ (LayerNorm থেকে RMSNorm):** ১০০ স্তরের Deep Neural Network-এ সংখ্যাগুলো গুণ হতে হতে কোটি ছাড়িয়ে যেতে পারে (**Exploding**) অথবা শূন্য হয়ে যেতে পারে (**Vanishing**)। **LayerNorm** প্রতিটি টোকেনের ভেক্টর থেকে গড় (Mean) বিয়োগ করে ও স্ট্যান্ডার্ড ডেভিয়েশন দিয়ে ভাগ করে। গবেষণায় দেখা গেছে, গড় বিয়োগ না করে শুধু **Root Mean Square (RMS)** দিয়ে ভাগ করলেই (**RMSNorm**) প্রায় একই নির্ভুলতা পাওয়া যায়, কিন্তু GPU-তে ১০–৩০% বেশি গতি মেলে।

```mermaid
flowchart LR
    T["Raw Text (বাংলা / English)"] --> BPE["BPE Tokenizer (Subword IDs)"]
    BPE --> EMB["Token Embedding Table"]
    EMB --> NORM["Pre-RMSNorm (Scale Stabilization)"]
    NORM --> ROPE["Q & K Projection + RoPE Rotation"]
    ROPE --> ATTN["Self-Attention (Relative Distance n-m)"]
    ATTN --> OUT["Next Token Logits"]
```

## ৪. Deep Math, Science & Engineering Layer (গভীর তত্ত্ব — PhD+ মানদণ্ড)

* **মূল সমীকরণ / সূত্র:**
  ১. **2D Rotary Positional Embedding (RoPE) ম্যাট্রিক্স:** অবস্থান $m$ এবং কম্পাঙ্ক $\theta_i = 10000^{-2i/d}$-এর জন্য একটি 2D জোড়া $(x_1, x_2)$-এর ঘূর্ণন:
  $$\begin{pmatrix} x_1' \\ x_2' \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix}$$
  ডট প্রোডাক্টের অসাধারণ ধর্ম:
  $$\langle \mathbf{R}_m \mathbf{q},\; \mathbf{R}_n \mathbf{k} \rangle = \mathbf{q}^T \mathbf{R}_m^T \mathbf{R}_n \mathbf{k} = \mathbf{q}^T \mathbf{R}_{n-m} \mathbf{k}$$

  ২. **RMSNorm (Root Mean Square Normalization):** $d$-মাত্রার ভেক্টর $\mathbf{x} = (x_1, \dots, x_d)$-এর জন্য:
  $$\text{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}, \qquad \bar{x}_i = \frac{x_i}{\text{RMS}(\mathbf{x})} \cdot \gamma_i$$
  এখানে $\gamma_i$ হলো শেখাযোগ্য স্কেল প্যারামিটার এবং $\epsilon \approx 10^{-6}$ শূন্য দিয়ে ভাগ ঠেকায়।

* **তুলনামূলক ছক (Normalization ও Positional Encoding পদ্ধতি):**

| পদ্ধতি | মূল কাজ | সুবিধা | সীমাবদ্ধতা | আধুনিক ব্যবহার |
| :--- | :--- | :--- | :--- | :--- |
| **BatchNorm** | ব্যাচ জুড়ে গড় ও ভেদাঙ্ক নরমালাইজ | CNN ও ছবি চিনতে দারুণ | ছোট ব্যাচ বা ভ্যারিয়েবল টেক্সটে দুর্বল | ResNet, Vision মডেল |
| **LayerNorm** | প্রতিটি টোকেনের ফিচার জুড়ে নরমালাইজ | ব্যাচ সাইজের ওপর নির্ভর করে না | গড় বের করায় বাড়তি কম্পিউট লাগে | GPT-2, BERT, আদি Transformer |
| **RMSNorm** | শুধু Root Mean Square দিয়ে স্কেলিং | ১০–৩০% দ্রুত, সহজ ও স্থিতিশীল | Mean-centering করে না (LLM-এ দরকারও নেই) | Gemma, Llama, Qwen, DeepSeek |
| **RoPE** | $Q, K$ ভেক্টরকে $m\theta$ কোণে ঘোরানো | আপেক্ষিক দূরত্ব ধরে রাখে, Long-Context উপযোগী | প্রশিক্ষণ দৈর্ঘ্যের বাইরে গেলে স্কেলিং (YaRN) লাগে | প্রায় সব আধুনিক LLM |

* **কোড / হার্ডওয়্যার / সিস্টেম ডিজাইন (Runnable Python: শূন্য থেকে BPE Tokenizer + RoPE আপেক্ষিক দূরত্ব প্রমাণ + RMSNorm):**

```python
import math
from collections import Counter

# 1. Mini Byte Pair Encoding (BPE) Tokenizer
def train_bpe(text: str, num_merges: int = 8):
    tokens = list(text.encode("utf-8"))
    merges = {}
    next_id = 256
    for _ in range(num_merges):
        pairs = Counter(zip(tokens, tokens[1:]))
        if not pairs:
            break
        best_pair, freq = pairs.most_common(1)[0]
        if freq < 2:
            break
        merges[best_pair] = next_id
        new_tokens = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == best_pair:
                new_tokens.append(next_id)
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        tokens = new_tokens
        next_id += 1
    return tokens, merges

# 2. 2D RoPE Rotation & Relative Distance Proof
def apply_rope_2d(vec: tuple[float, float], pos: int, theta: float = 0.5) -> tuple[float, float]:
    angle = pos * theta
    c, s = math.cos(angle), math.sin(angle)
    x1, x2 = vec
    return (x1 * c - x2 * s, x1 * s + x2 * c)

def dot(a: tuple[float, float], b: tuple[float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1]

# 3. RMSNorm
def rms_norm(x: list[float], eps: float = 1e-6) -> list[float]:
    rms = math.sqrt(sum(v * v for v in x) / len(x) + eps)
    return [round(v / rms, 4) for v in x]

if __name__ == "__main__":
    sample = "banana bandana banana bandana"
    orig_bytes = len(sample.encode("utf-8"))
    compressed_tokens, merges = train_bpe(sample, num_merges=8)
    print(f"BPE: {orig_bytes} bytes -> {len(compressed_tokens)} tokens ({len(merges)} merges)")

    # Verify RoPE depends ONLY on relative distance (n - m = 3)
    q, k = (1.2, -0.7), (0.5, 1.4)
    score_pos_2_5 = dot(apply_rope_2d(q, pos=2), apply_rope_2d(k, pos=5))
    score_pos_10_13 = dot(apply_rope_2d(q, pos=10), apply_rope_2d(k, pos=13))
    print(f"RoPE dot(m=2, n=5)   = {score_pos_2_5:.6f}")
    print(f"RoPE dot(m=10, n=13) = {score_pos_10_13:.6f}")
    print("Relative distance invariant:", math.isclose(score_pos_2_5, score_pos_10_13, rel_tol=1e-9))

    # Verify RMSNorm stabilizes huge activations
    raw_vec = [120.0, -40.0, 80.0, 20.0]
    normed = rms_norm(raw_vec)
    print("RMSNorm output:", normed)
```

* **Edge Cases ও Failure Modes:**
  1. **SolidGoldMagikarp (Glitch Tokens):** BPE টোকেনাইজার যদি এমন কোনো টোকেন তৈরি করে যা ডেটাসেটের এক জায়গায় ছিল কিন্তু মূল ট্রেনিংয়ের সময় বাদ পড়েছে, তবে তার Embedding ওয়েট কখনোই আপডেট হয় না—ফলে ওই টোকেন ইনপুটে দিলে LLM উদ্ভট বা অসংলগ্ন উত্তর দেয়।
  2. **বাংলা ও কম-রিসোর্স ভাষার "Tokenizer Tax":** ইংরেজির তুলনায় বাংলায় ৩–৪ গুণ বেশি টোকেন লাগলে বাংলা ব্যবহারকারীর API খরচ ৩–৪ গুণ বেড়ে যায়, কনটেক্সট উইন্ডো ৩–৪ গুণ ছোট হয়ে যায়, এবং রেসপন্স ৩–৪ গুণ ধীর হয়।
  3. **RoPE Extrapolation ব্যর্থতা:** ৪,০৯৬ টোকেন দৈর্ঘ্যে ট্রেন হওয়া মডেলকে হঠাৎ ৩২,০০০ টোকেন দিলে উচ্চ-কম্পাঙ্কের কোণগুলো অচেনা অঞ্চলে চলে যায় এবং Perplexity আকাশে উঠে যায়। সমাধান হলো `NTK-Aware Scaling` বা `YaRN` দিয়ে $\theta$ বেস বাড়ানো।

## ৫. Game Theory & World Lens (কৌশলগত বিশ্লেষণ ও বাস্তব দুনিয়া)

| Game Theory উপাদান | এই অধ্যায়ের সাথে বাস্তব সংযোগ |
| :--- | :--- |
| **Players & Incentives** | AI কোম্পানিগুলো দ্রুত ও কম খরচে ইংরেজি ও কোড বেঞ্চমার্ক জিততে চায়; ফলে তারা ভোকাবুলারির বড় অংশ ইংরেজি-কেন্দ্রিক রাখে। অন্যদিকে বাংলা বা স্থানীয় ভাষার ব্যবহারকারীরা বাড়তি টোকেন খরচের শিকার হন। |
| **Dominant Strategy** | বহুভাষিক (Multilingual) সুষম ভোকাবুলারি তৈরি করা (যেমন ২৫৬k টোকেন ভোকাবুলারি) ও প্রোডাক্ট তৈরির সময় বাংলা টোকেন ফার্টিলিটি মেপে মডেল বাছাই করা। |
| **Red-Ocean / Exploitation Trap** | প্রতি মিলিয়ন টোকেনের দাম সস্তা দেখে কোনো API বেছে নেওয়া, কিন্তু না দেখা যে ওই মডেল বাংলায় ৩ গুণ বেশি টোকেন খায়—ফলে আসল বিল আসলে আরও বেশি পড়ে! |
| **Second-Order Effects** | ভালো বাংলা টোকেনাইজার তৈরি হলে বাংলাদেশের শিক্ষা, কৃষি ও স্বাস্থ্যসেবায় এআই-এর খরচ রাতারাতি অর্ধেকের নিচে নেমে আসবে এবং ক্ষুদ্র উদ্যোক্তারাও লোকাল মডেল চালাতে পারবেন। |

## ৬. Ethical & Moral Anchor (ধার্মিকতা, নৈতিকতা ও চরিত্রের ভিত্তি)

* **সৃষ্টিতত্ত্ব ও বিনয়:** আল্লাহ তায়ালা পৃথিবীতে নানা ভাষা ও বর্ণ সৃষ্টি করেছেন আমাদের পরিচয়ের জন্য। প্রযুক্তি যেন কোনো একটি ভাষার মানুষের জন্য সস্তা আর অন্য ভাষার মানুষের জন্য ব্যয়বহুল বৈষম্যের দেয়াল না তোলে—ভাষাগত ন্যায়বিচার (Linguistic Fairness) নিশ্চিত করা একজন প্রকৌশলীর নৈতিক দায়িত্ব।
* **নৈতিক সীমারেখা (Red Lines):** Tokenizer-এর দুর্বলতা বা অদ্ভুত Unicode অক্ষর ব্যবহার করে AI Safety ফিল্টার বাইপাস করা (Adversarial Token Smuggling) বা প্রতারণামূলক কাজ করা সম্পূর্ণ অনৈতিক।
* **আত্মমূল্যায়ন প্রশ্ন:** আমি যখন নিজের AI প্রজেক্ট বা বাংলা কনটেন্ট সিস্টেম বানাচ্ছি, তখন কি আমার দেশের সাধারণ মানুষ ও বাংলাভাষী শিক্ষার্থীদের সুবিধা ও সাশ্রয়ের কথা মাথায় রাখছি?

## ৭. Ultra-Creativity & Cross-Domain Synthesis (জিনিয়াস সংযোগ)

* **Cross-Domain সংযোগ:** সংগীতের **স্বরলিপি (Musical Notation)** আর `BPE + RoPE` একই নীতির ওপর দাঁড়িয়ে! গানের সাধারণ নোটগুলো একত্রিত হয়ে কর্ড বা মোটিফ (`BPE Token`) তৈরি করে, আর গানের তাল বা ছন্দ (`Beat / Phase Angle`) ঠিক `RoPE`-এর মতো প্রতিটি সুরের আপেক্ষিক দূরত্ব ও সময় ধরে রাখে।
* **"What If?" চ্যালেঞ্জ:** ধরুন আপনি একটি `ESP` মাইক্রোকন্ট্রোলারে বাংলা ভয়েস কমান্ডের জন্য ক্ষুদ্র একটি Transformer চালাতে চান। ২৫৬,০০০ টোকেনের টেবিল তো `ESP`-এর RAM-এ ধরবে না! আপনি কীভাবে মাত্র ১,০০০ বাংলা Subword টোকেন ও `RMSNorm` ব্যবহার করে একটি সুপার-ফাস্ট Tiny বাংলা মডেল ডিজাইন করবেন?

## ৮. Build-from-Scratch Challenge (হাতেকলমে প্রমাণ)

1. **Level 0–1 (শিশু ও নতুনদের জন্য — ৳০ হোম এক্সপেরিমেন্ট ও Feynman Test):**
   * **৳০ কাগজের BPE মার্জ গেম:** একটি কাগজে লিখুন: `কাকা কাকে কাক ডাকে`। প্রথম ধাপে প্রতিটি অক্ষরকে আলাদা বাক্সে ঘিরুন। এবার দেখুন কোন দুটি অক্ষর পাশাপাশি সবচেয়ে বেশিবার এসেছে (`কা` এসেছে ৩ বার, `ক` + `া`)। সব `কা`-কে একটি নতুন কোড `#1` দিয়ে বদলে দিন! দেখুন তো পুরো বাক্যটি কত ছোট হয়ে গেল। এটাই BPE কম্প্রেশন!
   * **Feynman Test:** একজন বন্ধুকে "ঘড়ির কাঁটা ঘুরিয়ে শব্দের দূরত্ব মাপা" (`RoPE`) উপমাটি ১ মিনিটে বুঝিয়ে বলুন।
2. **Level 2–3 (Builder / Engineer):**
   * উপরের Python কোডে একটি বাংলা অনুচ্ছেদ ও একই অর্থের ইংরেজি অনুচ্ছেদ দিয়ে `train_bpe` চালান এবং দেখুন UTF-8 বাইট সংখ্যা বনাম মার্জের পর টোকেন সংখ্যা দুই ভাষায় কতটা আলাদা হয়।
3. **PhD+ (Research & Invention):**
   * **Byte-Level / Tokenizer-Free Models (যেমন Meta-র Byte Latent Transformer - BLT)** নিয়ে পড়াশোনা করুন: BPE পুরোপুরি বাদ দিয়ে Entropy অনুযায়ী ডাইনামিক প্যাচিং করলে বাংলা ভাষার দক্ষতা কীভাবে বদলে যায়, তার ১ পাতার তুলনামূলক নোট লিখুন।

## ৯. নিজেকে যাচাই করুন (Self-Check Questions)

1. অনেক LLM "strawberry" শব্দে কয়টি `r` আছে তা গুনতে ভুল করে কেন?
   <details><summary>উত্তর দেখুন</summary>কারণ `BPE` টোকেনাইজার শব্দটিকে আলাদা অক্ষরে না ভেঙে বড় Subword টুকরোয় (যেমন `str`, `aw`, `berry`) ভাগ করে সংখ্যায় রূপান্তর করে। মডেল সরাসরি প্রতিটি অক্ষর দেখে না, বরং টোকেন আইডি দেখে।</details>

2. `RoPE` (Rotary Positional Embedding)-এর মূল গাণিতিক সুবিধা কী?
   <details><summary>উত্তর দেখুন</summary>অবস্থান $m$ ও $n$-এ থাকা Query ও Key ভেক্টরকে ঘোরানোর পর তাদের ডট প্রোডাক্ট শুধু আপেক্ষিক দূরত্ব $(n - m)$-এর ওপর নির্ভর করে। ফলে বাক্য যেখানেই শুরু হোক, দুটি শব্দের মধ্যকার দূরত্বের সম্পর্ক অপরিবর্তিত থাকে।</details>

3. আধুনিক LLM-এ `LayerNorm`-এর বদলে `RMSNorm` বেশি জনপ্রিয় কেন?
   <details><summary>উত্তর দেখুন</summary>`RMSNorm` গড় (Mean) হিসাব ও বিয়োগ করার ধাপ বাদ দিয়ে শুধু Root Mean Square দিয়ে ভাগ করে। এতে গুণগত মান প্রায় একই থাকে, কিন্তু GPU-তে মেমরি ও গণনার সময় ১০–৩০% সাশ্রয় হয়।</details>

## ১০. Mastery Checklist ও নেভিগেশন

- [ ] `Feynman Test` পাস করেছি (লেগো ব্লক ও ঘড়ির কাঁটার উপমা দিয়ে BPE ও RoPE বোঝাতে পারি)।
- [ ] `BPE`, `RoPE` ঘূর্ণন ম্যাট্রিক্স ও `RMSNorm` সমীকরণ এবং তাদের `Failure Mode` বুঝেছি।
- [ ] Python কোড চালিয়ে RoPE-এর আপেক্ষিক দূরত্ব অপরিবর্তনীয়তা ও RMSNorm যাচাই করেছি।
- [ ] বাংলা ভাষার "Tokenizer Tax" (`Game Theory` ও নৈতিকতা) বিশ্লেষণ করেছি।
- [ ] **Build-from-Scratch Challenge** (৳০ কাগজের BPE মার্জ গেম) সম্পন্ন করেছি।

| পূর্ববর্তী অধ্যায় | মূল সূচিপত্র | পরবর্তী অধ্যায় |
| :--- | :--- | :--- |
| [Lesson 16: Bayesian Deep Learning, Uncertainty Calibration ও Active Learning](../17-bayesian-deep-learning-uncertainty-and-active-learning/lesson-16-bayesian-deep-learning-uncertainty-calibration-and-active-learning.md) | [Part-00-Master-Index](https://github.com/MahediIslamNadim/Part-00-Master-Index) | `Lesson 18: প্রস্তুত হচ্ছে` |
