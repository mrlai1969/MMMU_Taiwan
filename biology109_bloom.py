"""
biology109_bloom.py
────────────────────────────
109學年度指定科目考試生物考科（選擇題48題，單選32題＋多選16題）推論評測腳本。
在原版 biology109_test.py 基礎上，新增 Bloom 認知層次分類功能。

推論伺服器必須在執行此腳本前已啟動（或使用 --dry-run 模式）。

新增功能（對比原版 biology109_test.py）：
  * Bloom 分類  — 每題作答後，額外呼叫 OpenAI-compatible API 判斷
                   該題屬於 Bloom 六層次中的哪一層，並給出完整中文分類理由
  * --bloom-url — 指定 Bloom 分類使用的推論伺服器（預設與主推論伺服器相同）
  * --bloom-model — 指定 Bloom 分類使用的模型（預設與主模型相同）
  * --skip-bloom — 停用 Bloom 分類（行為與原版完全相同）
  * CSV 新增欄位：Bloom_Level、Bloom_Name、Bloom_Reasoning
  * HTML 每張卡片新增 Bloom 分類色塊（依層次顯示不同顏色）
  * HTML 頁尾新增 Bloom 層次分布統計橫條圖
  * LOG 完整記錄每題的 Bloom 層次與分類理由

Bloom 六層次定義（生物考科適用）：
  1. 記憶 (Remember)  — 回憶或辨識生物事實：定義、列舉、命名生物構造或概念
  2. 理解 (Understand) — 解釋生理機制、比較生物特徵、摘要實驗原理
  3. 應用 (Apply)     — 在新情境中套用生物知識：分析實驗數據、計算遺傳比例、推斷結果
  4. 分析 (Analyze)   — 解讀圖表、推導調節機制、歸因實驗異常、找出生物關係
  5. 評鑑 (Evaluate)  — 批判實驗設計、評估假說、基於科學標準下決策
  6. 創造 (Create)    — 整合知識設計新實驗或方案（指考較少出現）

資料集路徑（預設）：與本腳本同目錄的 biology_109.jsonl（48 題）
有圖題：Q8（圖1）、Q12（圖2）、Q31（圖3）、Q32（圖3）、Q35（圖4）、
        Q44（圖5）、Q47（圖6）、Q48（圖6）

Usage:
    python biology109_bloom.py <model_name> [output.csv]
                         [--local biology_109.jsonl]
                         [--port 8080] [--base-url http://localhost:8080/v1]
                         [--bloom-url http://localhost:8080/v1]
                         [--bloom-model <model_name>]
                         [--timeout 900] [--retries 5]
                         [--skip-bloom] [--dry-run]

Defaults:
    output       = <model_name>_biology_109_bloom.csv
    local        = biology_109.jsonl (relative to this script)
    port         = 8080
    base-url     = http://localhost:<port>/v1
    bloom-url    = 同 base-url（預設使用同一台推論伺服器）
    bloom-model  = 同 model_name（預設使用同一個模型）
    timeout      = 900s / 題
    retries      = 5
    skip-bloom   = off（預設啟用 Bloom 分類）
    dry-run      = off

Examples:
    python biology109_bloom.py Qwen3-VL-30B-A3B-Instruct-Q8_0

    # 用不同模型做 Bloom 分類：
    python biology109_bloom.py Qwen3-VL-30B-A3B-Instruct-Q8_0 \\
        --bloom-url http://localhost:9090/v1 --bloom-model Qwen3-8B

    # 停用 Bloom（與原版行為相同）：
    python biology109_bloom.py Qwen3-VL-30B-A3B-Instruct-Q8_0 --skip-bloom

    python biology109_bloom.py Qwen3-VL-30B-A3B-Instruct-Q8_0 --dry-run
"""

import os
import re
import csv
import sys
import base64
import io
import json
import requests
from tqdm import tqdm

# ── 隨附的 109年指考生物 48題 本地資料集（與本檔案放在同一目錄下）──────────────
SCRIPT_DIR        = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LOCAL_SET = os.path.join(SCRIPT_DIR, "biology_109.jsonl")

# 多選題在答案字串中使用的合法字母
VALID_LETTERS = set("ABCDE")

# ── Bloom 認知層次常數 ────────────────────────────────────────────────────────
BLOOM_LEVELS = {
    1: {"name": "記憶 (Remember)",   "color": "#27ae60", "bg": "#eafaf1"},
    2: {"name": "理解 (Understand)", "color": "#2980b9", "bg": "#eaf4fb"},
    3: {"name": "應用 (Apply)",      "color": "#d68910", "bg": "#fef9e7"},
    4: {"name": "分析 (Analyze)",    "color": "#7d3c98", "bg": "#f5eef8"},
    5: {"name": "評鑑 (Evaluate)",   "color": "#c0392b", "bg": "#fdedec"},
    6: {"name": "創造 (Create)",     "color": "#17202a", "bg": "#f2f3f4"},
}

# ── Bloom 分類 Prompt（生物科版）────────────────────────────────────────────────
BLOOM_PROMPT_TEMPLATE = """\
你是一位高中生物教育評量專家，請判斷以下這道109年台灣指定科目考試生物題屬於 Bloom 認知分類法（Bloom's Taxonomy）哪一層次。

【題目】
{question}

【選項】
{options}

【正確答案】{answer}
【題型】{q_type}

Bloom 六層次定義（以生物學習脈絡說明）：
1. 記憶 (Remember)  — 回憶或辨識生物事實：定義名詞、列舉構造、命名生物分類或週期
2. 理解 (Understand) — 解釋或分類生物概念：說明生理機制、比較生物特徵、摘要實驗原理
3. 應用 (Apply)     — 在新情境套用生物知識：計算遺傳比例、分析實驗數據、套用生化程序推斷結果
4. 分析 (Analyze)   — 解讀圖表關係、推導調節機制、歸因實驗異常、找出生物交互作用規律
5. 評鑑 (Evaluate)  — 批判實驗設計的合理性、評估假說的正確性、基於科學標準做出判斷
6. 創造 (Create)    — 整合跨領域知識設計新實驗或提出新方案（台灣指考極少出現）

分類判斷要點：
- 若題目只需背誦課本知識（「何者正確」類）但無需推理 → 記憶或理解
- 若需要比較多個概念間的差異或解釋機制 → 理解
- 若提供新情境（如閱讀題、數據表）需套用概念計算或推斷 → 應用
- 若需解讀圖表結構或找出因果關係 → 分析
- 若需評估實驗設計的優劣或判斷研究結論是否合理 → 評鑑
- 多選題通常比單選題要求更高階的認知層次

請只回覆以下格式的 JSON，不要有任何其他文字：
{{"level": <1-6的整數>, "name": "<層次名稱>", "reasoning": "<150字以內的中文分類理由，說明此題的認知要求，引用題目關鍵詞句作為證據>"}}"""


# ── Argument parser ───────────────────────────────────────────────────────────
def parse_args():
    args = sys.argv[1:]
    if not args:
        print("Usage: python biology109_bloom.py <model_name> [output.csv]")
        print("       [--local <path/to/dataset.jsonl>] [--dry-run] [--skip-bloom]")
        print("       [--port 8080] [--base-url http://localhost:8080/v1]")
        print("       [--bloom-url http://localhost:8080/v1] [--bloom-model <name>]")
        print(f"       (預設 --local 為隨附的 48 題資料集: {DEFAULT_LOCAL_SET})")
        sys.exit(1)

    model_name   = args[0]
    port         = 8080
    base_url     = None
    max_tokens   = 2048
    timeout_secs = 900
    max_retries  = 5
    local_path   = DEFAULT_LOCAL_SET
    dry_run      = False
    bloom_url    = None   # None → 與 base_url 相同
    bloom_model  = None   # None → 與 model_name 相同
    skip_bloom   = False

    csv_out = None
    if len(args) >= 2 and not args[1].startswith("--"):
        csv_out = args[1]
        flag_start = 2
    else:
        flag_start = 1

    i = flag_start
    while i < len(args):
        if   args[i] == "--local"       and i + 1 < len(args): local_path   = args[i+1]; i += 2
        elif args[i] == "--port"        and i + 1 < len(args): port         = int(args[i+1]); i += 2
        elif args[i] == "--base-url"    and i + 1 < len(args): base_url     = args[i+1]; i += 2
        elif args[i] == "--max-tokens"  and i + 1 < len(args): max_tokens   = int(args[i+1]); i += 2
        elif args[i] == "--timeout"     and i + 1 < len(args): timeout_secs = int(args[i+1]); i += 2
        elif args[i] == "--retries"     and i + 1 < len(args): max_retries  = int(args[i+1]); i += 2
        elif args[i] == "--bloom-url"   and i + 1 < len(args): bloom_url    = args[i+1]; i += 2
        elif args[i] == "--bloom-model" and i + 1 < len(args): bloom_model  = args[i+1]; i += 2
        elif args[i] == "--skip-bloom": skip_bloom = True; i += 1
        elif args[i] == "--dry-run":    dry_run    = True; i += 1
        else: i += 1

    if not os.path.isfile(local_path):
        print(f"[錯誤] 找不到本地資料集檔案: {local_path}")
        sys.exit(1)
    subject = os.path.splitext(os.path.basename(local_path))[0]

    if csv_out is None:
        csv_out = f"{model_name}_{subject}_bloom.csv"
    if base_url is None:
        base_url = f"http://localhost:{port}/v1"

    return (model_name, csv_out, subject, port, max_tokens, base_url,
            timeout_secs, max_retries, local_path, dry_run,
            bloom_url, bloom_model, skip_bloom)


# ── Image → base64 data URL ───────────────────────────────────────────────────
def pil_to_base64(pil_img):
    """Convert a PIL Image to a base64-encoded JPEG data URL."""
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=90)
    return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}"


# ── Build vision message content ──────────────────────────────────────────────
def build_message_content(item):
    """
    Construct the OpenAI-compatible 'content' for a multimodal message.
    Returns: (content, option_lines, has_images)
    """
    import ast
    question    = item.get("question", "")
    options_raw = item.get("options", "")
    q_type      = item.get("question_type", "single-choice")
    is_multi    = q_type == "multi-choice"

    try:
        options = ast.literal_eval(options_raw) if isinstance(options_raw, str) else options_raw
    except Exception:
        options = options_raw if isinstance(options_raw, list) else []

    option_labels = ["A", "B", "C", "D", "E", "F", "G", "H"]
    option_lines  = "\n".join(
        f"{option_labels[i]}. [圖{option_labels[i]}]"
        if isinstance(opt, str) and opt.startswith("<image ")
        else f"{option_labels[i]}. {opt}"
        for i, opt in enumerate(options)
    )

    if is_multi:
        suffix = (
            f"\n{option_lines}\n\n"
            "This is a MULTIPLE-RESPONSE question — one or more options may be correct. "
            "You must select ALL options that are correct (and only those).\n"
            "Please reason through this question step by step, then state your final answer.\n"
            "Format your response as:\n"
            "Reasoning: <your chain-of-thought here>\n"
            "Answer: <all correct letters with no separator, e.g. AC or ABE — sorted A→E>"
        )
    else:
        suffix = (
            f"\n{option_lines}\n\n"
            "Please reason through this question step by step, then state your final answer.\n"
            "Format your response as:\n"
            "Reasoning: <your chain-of-thought here>\n"
            "Answer: <single letter A/B/C/D/E>"
        )

    images = {}
    for idx in range(1, 8):
        img = item.get(f"image_{idx}")
        if img is None:
            continue
        try:
            w, h = img.size
            if w > 1 and h > 1:
                images[idx] = img
        except Exception:
            pass

    if not images:
        clean_q = re.sub(r"<image \d+>", "", question).strip()
        return clean_q + suffix, option_lines, False

    parts   = re.split(r"(<image \d+>)", question)
    content = []
    for part in parts:
        m = re.match(r"<image (\d+)>", part)
        if m:
            img_idx = int(m.group(1))
            if img_idx in images:
                try:
                    content.append({"type": "image_url",
                                    "image_url": {"url": pil_to_base64(images[img_idx])}})
                except Exception as e:
                    content.append({"type": "text", "text": f"[Image {img_idx} error: {e}]"})
        elif part.strip():
            content.append({"type": "text", "text": part})

    content.append({"type": "text", "text": suffix})
    return content, option_lines, True


def _extract_choice_letters(s):
    """Pull out answer letters from a string using a 'whole-word' rule."""
    letters = []
    for word in re.findall(r'[A-Za-z]+', s):
        word = word.upper()
        if word and set(word) <= VALID_LETTERS:
            letters.extend(word)
    return letters


# ── Parse model output → set of letters (for multi-choice grading) ───────────
def parse_answer_multi(text):
    upper = text.upper().strip()
    m = re.search(r'(?:^|\n)\s*ANSWER\s*[:：]\s*(.+?)(?:\n\s*\n|$)', upper,
                  re.MULTILINE | re.DOTALL)
    if m:
        letters = _extract_choice_letters(m.group(1))
        if letters:
            return "".join(sorted(set(letters)))
    m = re.search(r'(?:answer|答案)\s*(?:is\s+|[:：]\s*)?(.+?)(?:[.。]|$)', upper, re.IGNORECASE)
    if m:
        letters = _extract_choice_letters(m.group(1))
        if letters:
            return "".join(sorted(set(letters)))
    letters = _extract_choice_letters(upper)
    if letters:
        return "".join(sorted(set(letters)))
    return ""


# ── Parse model output → single letter (for single-choice grading) ──────────
def parse_answer(text):
    upper = text.upper().strip()
    m = re.search(r'(?:^|\n)\s*ANSWER\s*[:：]\s*\**\s*([A-H])\b', upper, re.MULTILINE)
    if m:
        return m.group(1)
    for pat in [
        r'(?:answer|答案)\s*(?:is\s+|[:：])\s*\**\s*([A-H])\b',
        r'\b([A-H])\s*[.。）)]\s*(?:is\s+)?(?:correct|right|最終|final)',
        r'^\s*\**([A-H])\**\s*$',
        r'\(([A-H])\)',
    ]:
        m = re.search(pat, upper, re.IGNORECASE | re.MULTILINE)
        if m:
            return m.group(1)
    matches = list(re.finditer(r'\b([A-H])\b', upper))
    if matches:
        return matches[-1].group(1)
    return "None"


# ── Load local MMMU-format JSONL dataset ─────────────────────────────────────
def load_local_dataset(jsonl_path):
    from PIL import Image
    base_dir = os.path.dirname(os.path.abspath(jsonl_path))
    items = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[警告] 第 {line_no} 行 JSON 解析失敗，已略過: {e}")
                continue
            for idx in range(1, 8):
                key = f"image_{idx}"
                val = rec.get(key)
                if val:
                    img_path = val if os.path.isabs(val) else os.path.join(base_dir, val)
                    try:
                        img = Image.open(img_path)
                        img.load()
                        rec[key] = img
                    except Exception as e:
                        print(f"[警告] 無法讀取圖片 {img_path}: {e}")
                        rec[key] = None
                else:
                    rec[key] = None
            items.append(rec)
    return items


# ── Bloom 分類：呼叫 OpenAI-compatible API ────────────────────────────────────
def classify_bloom(question, options, answer, q_type,
                   bloom_chat_url, bloom_model_name, headers, timeout_secs):
    """
    呼叫推論伺服器，對一道生物試題進行 Bloom 認知層次分類。

    Returns:
        {"level": int(1-6), "name": str, "reasoning": str}
        失敗時回傳 {"level": 0, "name": "分類失敗", "reasoning": "<error>"}
    """
    prompt = BLOOM_PROMPT_TEMPLATE.format(
        question=question,
        options=options,
        answer=answer,
        q_type="多選題" if q_type == "multi-choice" else "單選題",
    )
    payload = {
        "model": bloom_model_name,
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是高中生物教育評量專家，精通 Bloom 認知分類法。"
                    "請嚴格按照指定 JSON 格式回答，不得輸出 JSON 以外的文字。"
                    "reasoning 欄位須以中文撰寫，引用題目中的關鍵詞句說明分類依據，"
                    "須具體說明「此題要求考生做什麼認知活動」，而非只描述題目主題。"
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens":  600,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        resp = requests.post(bloom_chat_url, headers=headers, json=payload, timeout=timeout_secs)
        if not resp.ok:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        raw = resp.json()["choices"][0]["message"]["content"].strip()
        # 剝除模型可能包裹的 markdown fence
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw)
        result = json.loads(raw)
        level  = int(result.get("level", 0))
        if level not in BLOOM_LEVELS:
            raise ValueError(f"Level {level} 超出範圍 1-6")
        return {
            "level":     level,
            "name":      result.get("name", BLOOM_LEVELS[level]["name"]),
            "reasoning": result.get("reasoning", "（未提供理由）"),
        }
    except Exception as e:
        return {"level": 0, "name": "分類失敗", "reasoning": str(e)}


# ── Main ──────────────────────────────────────────────────────────────────────
def run_mmmu_test():
    (model_name, csv_filename, subject, port, max_tokens, base_url,
     timeout_secs, max_retries, local_path, dry_run,
     bloom_url, bloom_model, skip_bloom) = parse_args()

    chat_url         = f"{base_url}/chat/completions"
    headers          = {"Content-Type": "application/json"}
    bloom_chat_url   = f"{bloom_url}/chat/completions" if bloom_url else f"{base_url}/chat/completions"
    bloom_model_name = bloom_model if bloom_model else model_name

    print(f"[設定] Server:    {base_url}")
    print(f"[設定] Model:     {model_name}")
    if not skip_bloom:
        print(f"[設定] Bloom分類: {bloom_chat_url}  model={bloom_model_name}")
    else:
        print(f"[設定] Bloom分類: 已停用 (--skip-bloom)")
    if dry_run:
        print("[設定] 模式:      DRY-RUN（只組訊息與圖片，不會呼叫推論伺服器）")

    # ── Auto-detect real model ID from server ─────────────────────────────────
    if not dry_run:
        try:
            r = requests.get(f"{base_url}/models", timeout=10)
            server_model_id = r.json()["data"][0]["id"]
            if server_model_id != model_name:
                print(f"[注意] 傳入 model_name={model_name!r}")
                print(f"[注意] Server 回報 model ID={server_model_id!r}")
                print(f"[修正] 改用 server 回報的 model ID")
                model_name       = server_model_id
                bloom_model_name = bloom_model if bloom_model else model_name
        except Exception as e:
            print(f"[警告] 無法取得 server model ID，使用傳入值: {e}")

    # ── Load dataset ──────────────────────────────────────────────────────────
    print(f"[載入] 載入本地資料集: {local_path}")
    dataset     = load_local_dataset(local_path)
    total_count = len(dataset)
    if total_count == 0:
        print("[錯誤] 資料集為空"); return

    log_filename  = os.path.splitext(csv_filename)[0] + ".log"
    html_filename = os.path.splitext(csv_filename)[0] + ".html"
    correct_count = 0
    single_total, single_correct = 0, 0
    multi_total,  multi_correct  = 0, 0
    bloom_counts  = {lvl: 0 for lvl in range(0, 7)}  # 0 = 失敗/跳過

    # ── Initialise CSV ────────────────────────────────────────────────────────
    with open(csv_filename, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerow([
            "Question_ID", "Subject", "Question_Type",
            "Question_Preview", "Options_Preview",
            "Chain_of_Thought", "Model_Answer", "Standard_Answer", "Is_Correct",
            "Bloom_Level", "Bloom_Name", "Bloom_Reasoning",
        ])

    # ── Initialise HTML ───────────────────────────────────────────────────────
    html_header = f"""<!DOCTYPE html>
<html lang="zh-TW">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>109年指考生物 推論結果（含 Bloom 分類）</title>
    <style>
        body {{ font-family: Arial, sans-serif; background:#f4f4f9; color:#333; margin:20px; }}
        .container {{ max-width:960px; margin:auto; }}
        .card {{ background:#fff; padding:20px; margin-bottom:20px; border-radius:8px;
                 box-shadow:0 2px 4px rgba(0,0,0,.1); }}
        .correct   {{ border-left:5px solid #2ecc71; }}
        .incorrect {{ border-left:5px solid #e74c3c; }}
        .skip      {{ border-left:5px solid #95a5a6; }}
        img {{ max-width:100%; max-height:400px; margin-top:10px;
               border:1px solid #ddd; border-radius:4px; }}
        .header {{ text-align:center; margin-bottom:40px; }}
        h3 {{ margin-top:0; }}
        .tag {{ display:inline-block; padding:3px 8px; border-radius:4px;
                font-size:12px; font-weight:bold; color:#fff; }}
        .correct-tag   {{ background:#2ecc71; }}
        .incorrect-tag {{ background:#e74c3c; }}
        /* Chain-of-thought */
        .cot-block {{
            background:#f8f6ff; border:1px solid #c9b8f0; border-radius:6px;
            padding:12px 16px; margin-top:10px; font-size:.92em;
            line-height:1.6; white-space:pre-wrap; word-break:break-word;
        }}
        .cot-label {{
            font-weight:bold; color:#6c3fc5; font-size:.85em;
            text-transform:uppercase; letter-spacing:.05em; margin-bottom:6px;
        }}
        .answer-row {{ display:flex; gap:24px; margin-top:10px; font-size:.95em; }}
        .answer-row span {{ font-weight:bold; }}
        .ans-model {{ color:#2471a3; }}
        .ans-std   {{ color:#1e8449; }}
        details summary {{
            cursor:pointer; color:#6c3fc5; font-weight:bold;
            font-size:.88em; user-select:none; margin-top:8px;
        }}
        details[open] summary {{ margin-bottom:6px; }}
        /* ── Bloom 分類區塊 ── */
        .bloom-block {{
            margin-top:14px; border-radius:6px; padding:11px 15px; font-size:.9em;
        }}
        .bloom-level-badge {{
            display:inline-block; padding:3px 11px; border-radius:12px;
            font-weight:bold; font-size:.85em; color:#fff; margin-bottom:7px;
        }}
        .bloom-reasoning {{
            color:#333; line-height:1.7; margin-top:4px;
            font-size:.92em; white-space:pre-wrap;
        }}
        .bloom-reasoning strong {{ color:#555; }}
        /* ── Bloom 統計橫條圖 ── */
        .bloom-summary {{
            margin-top:30px; padding:20px; background:#fff;
            border-radius:8px; box-shadow:0 2px 4px rgba(0,0,0,.1);
        }}
        .bloom-bar-wrap  {{ display:flex; align-items:center; gap:10px;
                            margin-bottom:8px; font-size:.9em; }}
        .bloom-bar-label {{ width:170px; flex-shrink:0; font-weight:600; }}
        .bloom-bar-bg    {{ flex:1; background:#eee; border-radius:4px; height:22px; }}
        .bloom-bar-fill  {{
            height:100%; border-radius:4px; display:flex; align-items:center;
            padding-left:8px; font-size:.8em; font-weight:bold;
            color:#fff; min-width:0; transition:width .5s;
        }}
        .bloom-bar-count {{ width:36px; text-align:right; color:#666; font-weight:600; }}
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <h1>109年指考生物考科 推論詳細結果</h1>
        <p><strong>Model:</strong> {model_name} &nbsp;|&nbsp;
           <strong>Dataset:</strong> {subject} &nbsp;|&nbsp;
           <strong>Questions:</strong> {total_count}</p>
        {"<p><em>Bloom 分類功能：<strong>已啟用</strong></em></p>" if not skip_bloom else
         "<p><em>Bloom 分類功能：已停用</em></p>"}
    </div>
"""
    with open(html_filename, "w", encoding="utf-8") as f:
        f.write(html_header)
    if os.path.exists(log_filename):
        os.remove(log_filename)

    bloom_flag_str = "停用" if skip_bloom else f"啟用（model={bloom_model_name}）"
    print(f"[設定] Dataset:  {subject}  ({total_count} 題；單選32題，多選16題)")
    print(f"[設定] Bloom分類: {bloom_flag_str}")
    print(f"[設定] Timeout:  {timeout_secs}s / 題,  Retries: {max_retries}\n")

    pbar = tqdm(total=total_count, desc="推論進度", unit="題")

    for i, item in enumerate(dataset):
        q_id         = item.get("id", str(i + 1))
        subj         = item.get("subject", "")
        q_type       = item.get("question_type", "single-choice")
        is_multi     = q_type == "multi-choice"
        std_answer   = str(item.get("answer", "")).strip().upper()
        raw_question = item.get("question", "")

        if q_type not in ("single-choice", "multiple-choice", "multi-choice"):
            with open(log_filename, "a", encoding="utf-8") as f:
                f.write(f"=== Question {i+1} [{q_id}] [SKIP — {q_type}] ===\n\n")
            with open(html_filename, "a", encoding="utf-8") as f:
                f.write(f'<div class="card skip"><h3>Q{i+1} [{q_id}] – {subj}</h3>'
                        f'<p><em>Skipped (unsupported question_type)</em></p></div>\n')
            pbar.update(1)
            continue

        model_answer = "None"
        stdout_text  = ""
        status_tag   = "OK"
        option_lines = ""
        has_images   = False

        try:
            content, option_lines, has_images = build_message_content(item)

            if isinstance(content, list):
                system_block = {"type": "text", "text": (
                    "你是一位高中生物專家，擅長解答台灣指定科目考試題。"
                    "Some questions have exactly one correct option (single-choice); "
                    "others may have more than one correct option — the question text will tell you. "
                    "Think step by step before answering. "
                    "Always end your response with 'Answer: X' (single) or 'Answer: ABE' (multi).\n\n"
                )}
                messages = [{"role": "user", "content": [system_block] + content}]
            else:
                messages = [
                    {"role": "system", "content": (
                        "你是一位高中生物專家，擅長解答台灣指定科目考試題。"
                        "Some questions have exactly one correct option (single-choice); "
                        "others may have more than one correct option — the question text will tell you. "
                        "Think step by step before answering. "
                        "Always end your response with 'Answer: X' (single) or 'Answer: ABE' (multi)."
                    )},
                    {"role": "user", "content": content},
                ]

            payload = {
                "model": model_name,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
            }

            if dry_run:
                n_images = sum(
                    1 for b in (content if isinstance(content, list) else [])
                    if isinstance(b, dict) and b.get("type") == "image_url"
                )
                stdout_text  = (
                    f"[DRY-RUN] 已組成 messages（"
                    f"{'multimodal' if has_images else 'text-only'}, "
                    f"{n_images} 張圖片），未送出至伺服器。"
                )
                model_answer = "None"
                status_tag   = "DRYRUN"
            else:
                last_exc = None
                for attempt in range(max_retries):
                    try:
                        resp = requests.post(chat_url, headers=headers,
                                             json=payload, timeout=timeout_secs)
                        if not resp.ok:
                            try:
                                err_msg = resp.json().get("error", {}).get("message", resp.text)
                            except Exception:
                                err_msg = resp.text
                            raise RuntimeError(f"HTTP {resp.status_code}: {err_msg}")
                        stdout_text  = resp.json()["choices"][0]["message"]["content"].strip()
                        model_answer = (parse_answer_multi(stdout_text) if is_multi
                                        else parse_answer(stdout_text))
                        last_exc = None
                        break
                    except Exception as e:
                        last_exc = e
                        wait = 5 * (2 ** attempt)
                        print(f"\n[重試] 第 {attempt+1} 次失敗（{e}），{wait}s 後重試…")
                        import time; time.sleep(wait)
                if last_exc is not None:
                    raise last_exc

        except Exception as e:
            stdout_text  = str(e)
            model_answer = "ERROR"
            status_tag   = "FAIL"

        if status_tag == "OK" and is_multi:
            std_norm   = "".join(sorted(set(std_answer) & VALID_LETTERS))
            is_correct = (model_answer == std_norm) and bool(model_answer)
        elif status_tag == "OK":
            is_correct = (model_answer == std_answer)
        else:
            is_correct = False

        if is_correct and status_tag == "OK":
            correct_count += 1

        if status_tag != "DRYRUN":
            if is_multi:
                multi_total  += 1
                if is_correct: multi_correct  += 1
            else:
                single_total += 1
                if is_correct: single_correct += 1

        question_preview = str(raw_question)[:60].replace("\n", " ")

        # ── Extract Chain-of-Thought ──────────────────────────────────────────
        cot_text    = stdout_text
        answer_line = ""
        cot_match = re.search(
            r'(?i)reasoning\s*[:：]\s*(.*?)(?=\n*answer\s*[:：]|$)',
            stdout_text, re.DOTALL)
        ans_match = re.search(r'(?i)answer\s*[:：]\s*(.+)', stdout_text)
        if cot_match: cot_text    = cot_match.group(1).strip()
        if ans_match: answer_line = ans_match.group(1).strip()

        # ── Bloom 分類 ────────────────────────────────────────────────────────
        bloom_result = {"level": 0, "name": "未分類", "reasoning": ""}
        if not skip_bloom and status_tag in ("OK", "DRYRUN"):
            if dry_run:
                bloom_result = {
                    "level": 0,
                    "name": "未分類 (DRY-RUN)",
                    "reasoning": "Dry-run 模式，未呼叫 Bloom 分類 API。"
                }
            else:
                print(f"\r[Bloom] Q{i+1} 分類中…", end="", flush=True)
                bloom_result = classify_bloom(
                    question         = raw_question,
                    options          = option_lines,
                    answer           = std_answer,
                    q_type           = q_type,
                    bloom_chat_url   = bloom_chat_url,
                    bloom_model_name = bloom_model_name,
                    headers          = headers,
                    timeout_secs     = min(timeout_secs, 60),
                )
                print(
                    f"\r[Bloom] Q{i+1:02d} → "
                    f"L{bloom_result['level']} {bloom_result['name']:<25}",
                    flush=True,
                )
        bloom_counts[bloom_result["level"]] += 1

        # ── Append to CSV ─────────────────────────────────────────────────────
        with open(csv_filename, "a", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow([
                q_id, subj, q_type,
                question_preview,
                option_lines.replace("\n", "  "),
                cot_text[:300].replace("\n", " "),
                model_answer, std_answer, is_correct,
                bloom_result["level"],
                bloom_result["name"],
                bloom_result["reasoning"],
            ])

        # ── Append to LOG ─────────────────────────────────────────────────────
        with open(log_filename, "a", encoding="utf-8") as f:
            f.write(f"=== Question {i+1:02d} [{q_id}] [{status_tag}] ===\n")
            f.write(f"Subject: {subj} | Type: {q_type} | Has_Images: {has_images}\n")
            f.write(f"[Chain-of-Thought]\n{cot_text}\n")
            f.write(f"[Parsed Answer]   {model_answer}\n")
            f.write(f"[Standard Answer] {std_answer}\n")
            f.write(f"[Correct]         {is_correct}\n")
            if not skip_bloom:
                f.write(f"[Bloom Level]     L{bloom_result['level']} {bloom_result['name']}\n")
                f.write(f"[Bloom Reasoning] {bloom_result['reasoning']}\n")
            f.write("=" * 60 + "\n\n")

        # ── Build Bloom HTML block ────────────────────────────────────────────
        b_level  = bloom_result["level"]
        b_name   = bloom_result["name"]
        b_reason = (bloom_result["reasoning"]
                    .replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;'))
        if b_level in BLOOM_LEVELS:
            b_color, b_bg = BLOOM_LEVELS[b_level]["color"], BLOOM_LEVELS[b_level]["bg"]
        else:
            b_color, b_bg = "#999", "#f9f9f9"

        bloom_html = "" if skip_bloom else f"""
            <div class="bloom-block" style="background:{b_bg};border-left:4px solid {b_color};">
                <div>
                    <span class="bloom-level-badge" style="background:{b_color};">
                        🔬 L{b_level} {b_name}
                    </span>
                </div>
                <div class="bloom-reasoning"><strong>分類理由：</strong>{b_reason}</div>
            </div>"""

        # ── Append to HTML ────────────────────────────────────────────────────
        html_images = ""
        for idx in range(1, 8):
            img = item.get(f"image_{idx}")
            if img is not None:
                try:
                    w, h = img.size
                    if w > 1 and h > 1:
                        html_images += f'<img src="{pil_to_base64(img)}" alt="Image {idx}"/><br>'
                except Exception:
                    pass

        card_class = "correct" if is_correct else "incorrect"
        tag_class  = "correct-tag" if is_correct else "incorrect-tag"
        tag_text   = "✓ Correct" if is_correct else "✗ Incorrect"
        q_safe     = (raw_question.replace('&','&amp;').replace('<','&lt;')
                      .replace('>','&gt;').replace('\n','<br>'))
        opts_safe  = (option_lines.replace('&','&amp;').replace('<','&lt;')
                      .replace('>','&gt;').replace('\n','<br>'))
        cot_safe   = (cot_text.replace('&','&amp;').replace('<','&lt;')
                      .replace('>','&gt;'))
        raw_safe   = (stdout_text.replace('&','&amp;').replace('<','&lt;')
                      .replace('>','&gt;'))

        html_block = f"""
        <div class="card {card_class}">
            <h3>Q{i+1} &nbsp;<small style="color:#888;font-weight:normal">[{q_id}]</small>
                — {subj}
                <span class="tag {tag_class}">{tag_text}</span>
            </h3>
            <p><strong>Question:</strong><br>{q_safe}</p>
            {html_images}
            <p><strong>Options:</strong><br>{opts_safe}</p>

            <div class="cot-label">🧠 Chain of Thought</div>
            <div class="cot-block">{cot_safe}</div>

            <div class="answer-row">
                <span>Model answer: <span class="ans-model">{model_answer}</span></span>
                <span>Standard answer: <span class="ans-std">{std_answer}</span></span>
            </div>

            {bloom_html}

            <details>
                <summary>Raw model output</summary>
                <div class="cot-block" style="background:#fafafa;border-color:#ddd;color:#555">{raw_safe}</div>
            </details>
        </div>
"""
        with open(html_filename, "a", encoding="utf-8") as f:
            f.write(html_block)

        pbar.update(1)
        answered = i + 1
        if dry_run:
            pbar.set_postfix({"狀態": "已組訊息"})
        else:
            pbar.set_postfix({"準確率": f"{correct_count/answered*100:.1f}%"})

    pbar.close()
    final_accuracy = (correct_count / total_count * 100) if total_count > 0 else 0

    # ── HTML footer ───────────────────────────────────────────────────────────
    with open(html_filename, "a", encoding="utf-8") as f:
        if dry_run:
            f.write(f"<h2>Dry-run 完成：{total_count} 題訊息已成功組成（未呼叫伺服器）</h2>\n")
        else:
            spc = f"{single_correct/single_total*100:.1f}%" if single_total else "N/A"
            mpc = f"{multi_correct/multi_total*100:.1f}%"  if multi_total  else "N/A"
            f.write(
                f"<h2>整體準確率: {final_accuracy:.2f}%（{correct_count}/{total_count}）</h2>\n"
                f"<p>單選題 Q01–Q32: {single_correct}/{single_total} ({spc})　"
                f"多選題 Q21–Q35: {multi_correct}/{multi_total} ({mpc})</p>\n"
            )

        # ── Bloom 分布橫條圖 ──────────────────────────────────────────────────
        if not skip_bloom:
            classified_total = sum(bloom_counts.get(lvl, 0) for lvl in range(1, 7))
            f.write('<div class="bloom-summary"><h2>📊 Bloom 認知層次分布（109年指考生物）</h2>\n')
            for lvl, info in BLOOM_LEVELS.items():
                count = bloom_counts.get(lvl, 0)
                pct   = (count / classified_total * 100) if classified_total > 0 else 0
                f.write(
                    f'<div class="bloom-bar-wrap">'
                    f'<div class="bloom-bar-label" style="color:{info["color"]};">'
                    f'L{lvl} {info["name"]}</div>'
                    f'<div class="bloom-bar-bg">'
                    f'<div class="bloom-bar-fill" style="width:{pct:.0f}%;background:{info["color"]};">'
                    f'{count} 題</div></div>'
                    f'<div class="bloom-bar-count">{count}</div>'
                    f'</div>\n'
                )
            if bloom_counts.get(0, 0):
                f.write(f'<p style="color:#999;font-size:.85em;">分類失敗 / 跳過：'
                        f'{bloom_counts[0]} 題</p>\n')
            f.write('</div>\n')

        f.write("</div></body></html>")

    # ── Terminal summary ──────────────────────────────────────────────────────
    sep = "=" * 60
    print(f"\n{sep}")
    if dry_run:
        print(f"DRY-RUN 完成！（109年指考生物，共 {total_count} 題）")
        print(f"訊息／圖片皆已成功組成（未呼叫推論伺服器）")
        print("請檢查 LOG / HTML 輸出，確認每題題幹與圖片組合是否正確。")
    else:
        print(f"109年指考生物 評測完成！")
        print(f"總計答對 {correct_count} / {total_count} 題")
        print(f"整體準確率: {final_accuracy:.2f}%")
        if single_total:
            print(f"  單選題（{single_total}題）: {single_correct}/{single_total}"
                  f" = {single_correct/single_total*100:.1f}%")
        if multi_total:
            print(f"  多選題（{multi_total}題，需全對才計分）: {multi_correct}/{multi_total}"
                  f" = {multi_correct/multi_total*100:.1f}%")
        if not skip_bloom:
            print(f"\nBloom 認知層次分布：")
            for lvl, info in BLOOM_LEVELS.items():
                count = bloom_counts.get(lvl, 0)
                bar   = "█" * count + "░" * max(0, total_count - count)
                print(f"  L{lvl} {info['name']:<22} {bar}  {count} 題")
            if bloom_counts.get(0, 0):
                print(f"  ── 分類失敗：{bloom_counts[0]} 題")
    print(f"CSV  輸出: {csv_filename}")
    print(f"LOG  輸出: {log_filename}")
    print(f"HTML 輸出: {html_filename}")
    print(sep + "\n")


if __name__ == "__main__":
    run_mmmu_test()
