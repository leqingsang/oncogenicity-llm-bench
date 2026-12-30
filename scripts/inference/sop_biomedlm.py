# Adapted study script. Run in a fresh working directory. See scripts/inference/README.md.
import os
import csv
import torch
import re
import warnings
from collections import defaultdict
from transformers import AutoTokenizer, AutoModelForCausalLM

# 忽略冗余警告
warnings.filterwarnings("ignore")

# ===================== 核心：突变位点简化函数（确保碱基变化包含chr） =====================
def extract_core_variant(variant_str: str) -> str:
    """
    按优先级提取核心突变位点（碱基变化包含chr前缀）：
    1. 有氨基酸变化（p.开头）→ 提取p.xxx（如p.K601E）
    2. 无p.但有cDNA变化（c.开头）→ 提取c.xxx（如c.1-9A>C）
    3. 无c. → 提取完整的基因组碱基变化（含chr，如chr5:g.1295228G>A）
    """
    # 分割变异字符串（按/拆分）
    parts = variant_str.split('/')
    
    # 优先级1：提取氨基酸变化（p.开头）
    p_pattern = re.compile(r'p\.[A-Za-z0-9_]+')
    for part in parts:
        p_match = p_pattern.search(part)
        if p_match:
            return p_match.group()
    
    # 优先级2：提取cDNA变化（c.开头）
    c_pattern = re.compile(r'c\.[\d\-_A-Za-z>]+')
    for part in parts:
        c_match = c_pattern.search(part)
        if c_match:
            return c_match.group()
    
    # 优先级3：提取含chr的完整基因组碱基变化（核心修改：确保包含chr）
    # 匹配格式：chrX:g.数字+碱基变化（如chr5:g.1295228G>A、chr7:g.140453134T>C）
    g_pattern = re.compile(r'(chr\d+):g\.[\d_]+[A-Za-z]>[A-Za-z]')
    g_match = g_pattern.search(variant_str)
    if g_match:
        return g_match.group()  # 返回完整的chrX:g.xxx（如chr5:g.1295228G>A）
    
    # 兜底：返回原始字符串（防止匹配失败）
    return variant_str

# ===================== 1. 定义BioMedLM推理函数（仅替换位点，不修改Prompt） =====================
def classify_variant_oncogenicity(gene: str, variant: str, model, tokenizer):
    """
    调用BioMedLM模型推理单个变异位点的致癌性（仅简化位点，不修改Prompt）
    """
    # 调用简化函数提取核心突变位点（包含chr的碱基变化）
    core_variant = extract_core_variant(variant)
    
    # Prompt内容完全不变，仅替换位点为简化后的版本
    prompt = f"""
            **TASK:** Classify the oncogenicity of the somatic variant based on the ClinGen/CGC/VICC SOP guidelines. Evaluate the variant using the 17 criteria below, assign scores, calculate the total score considering all exclusion rules, and assign the category.  
            **VARIANT:**  
            - Gene: {gene}  
            - Variant: {core_variant}  
            **GUIDELINES:**  
            - **Evidence Types and Criteria Requirements (score in parentheses):**  
            - **Population Frequency:**  
                - SBVS1: Minor allele frequency is >5% in gnomAD in any 5 general continental populations: African, East Asian, European (non-Finnish), Latino, and South Asian. (-8)  
                - SBS1: Minor allele frequency is >1% in gnomAD in any 5 general continental populations: African, East Asian, European (non-Finnish), Latino, and South Asian. (-4)  
                - OP4: Absent from controls (or at an extremely low frequency) in gnomAD. (1)  
            - **Functional Assays:**  
                - OS2: Well-established in vitro or in vivo functional studies, supportive of an oncogenic effect of the variant. (4)  
                - SBS2: Well-established in vitro or in vivo functional studies show no oncogenic effects. (-4)  
            - **Predictive Information:**  
                - OVS1: Null variant (nonsense, frameshift, canonical ±1 or 2 splice sites, initiation codon, single-exon or multiexon deletion) in a bona fide tumor suppressor gene. (4)  
                - OM1: Located in a critical and well-established part of a functional domain (e.g., active site of an enzyme). (2)  
                - OM2: Protein length changes as a result of in-frame deletions/insertions in a known oncogene or tumor suppressor gene or stop-loss variants in a known tumor suppressor gene. (2)  
                - OM4: Missense variant at an amino acid residue where a different missense variant determined to be oncogenic (using this standard) has been documented. Amino acid difference from reference amino acid should be greater or at least approximately the same as for missense change determined to be oncogenic. (2)  
                - OP2: Somatic variant in a gene in a malignancy with a single genetic etiology. Example: retinoblastoma is caused by bi-allelic RB1 inactivation. (1)  
                - SBP2: A synonymous (silent) variant for which splicing prediction algorithms predict no effect on the splice consensus sequence nor the creation of a new splice site and the nucleotide is not highly conserved. (-1)  
            - **Cancer Hotspots:**  
                - OS3: Located in one of the hotspots in cancerhotspots.org with at least 50 samples with a somatic variant at the same amino acid position, and the same amino acid change count in cancerhotspots.org in at least 10 samples. (4)  
                - OM3: Located in one of the hotspots in cancerhotspots.org with <50 samples with a somatic variant at the same amino acid position, and the same amino acid change count in cancerhotspots.org is at least 10. (2)  
                - OP3: Located in one of the hotspots in cancerhotspots.org and the particular amino acid change count in cancerhotspots.org is below 10. (1)  
            - **Computational Predictions:**  
                - OP1: All used lines of computational evidence support an oncogenic effect of a variant (conservation/evolutionary, splicing effect, etc.). (1)  
                - SBP1: All used lines of computational evidence suggest no effect of a variant (conservation/evolutionary,splicing effect, etc.). (-1)  
            - **Exclusion Rules:**  
            - If OS1 is applicable, OS2 can be used only if functional studies are based on the particular nucleotide change of the variant.  
            - OS3 cannot be used if OS1 is applicable, unless it is possible to observe hotspots on the basis of the particular nucleotide change.  
            - OM1 cannot be used if OS1 or OS3 is applicable.  
            - OM2 cannot be used if OVS1 is applicable.  
            - OM3 cannot be used if OM1 or OM4 is applicable.  
            - **Scoring and Classification:** Sum scores from all applicable criteria after applying exclusion rules. Assign category: oncogenic (O, ≥10), likely oncogenic (LO, 6–9), VUS (0–5), likely benign (LB, -1–-6), benign (B, ≤-7).  
            **OUTPUT INSTRUCTION (STRICT):** Only output in the exact format: Classification: [oncogenic/likely oncogenic/VUS/likely benign/benign]; Score: [total score as integer]; Criteria: [comma-separated list of applicable criteria codes, e.g., OS1,OM2,OP1]. No additional text. Answer: 
            """

    # 输入处理（完全不变）
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=256,
        padding=False
    ).to("cuda:0" if torch.cuda.is_available() else "cpu")

    # 模型生成（完全不变）
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=500,
            temperature=1.0,  # Table S2 setting for reruns, not a record of historical settings.
            do_sample=True,
            num_beams=1,
            repetition_penalty=2.5,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            early_stopping=True,
            num_return_sequences=1,
            bad_words_ids=[
                [tid] for tid in tokenizer.encode("Classify oncogenicity variant somatic output category from") if tid != tokenizer.pad_token_id
            ]
        )

    # 结果解析（完全不变）
    prompt_text = tokenizer.decode(inputs.input_ids[0], skip_special_tokens=True).strip()
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    model_generated = generated_text[len(prompt_text):].strip()
    
    pattern = r"(oncogenic|likely oncogenic|VUS|likely benign|benign)"
    match = re.search(pattern, model_generated, re.IGNORECASE)
    if match:
        final_result = match.group(0).lower()
        final_result = "VUS" if final_result == "vus" else final_result
    else:
        final_result = model_generated

    return model_generated, final_result

# ===================== 2. 加载BioMedLM模型（完全不变） =====================
def load_biomedlm_model():
    """加载BioMedLM模型和Tokenizer（全局仅加载一次）"""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"使用设备：{device} | GPU：{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    model_path = os.getenv("BIOMEDLM_PATH","stanford-crfm/BioMedLM")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        padding_side='left'
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=False
    )
    model.eval()
    print("✅ BioMedLM模型加载完成！")
    return model, tokenizer

# ===================== 3. 读取CSV并批量推理（完全不变） =====================
def process_94variants(input_file: str, output_file: str):
    """
    读取94variants.csv，批量调用BioMedLM推理，存储结果
    """
    model, tokenizer = load_biomedlm_model()

    all_rows = []
    unique_combinations = defaultdict(list)
    header = None

    with open(input_file, 'r', encoding='utf-8') as infile:
        reader = csv.reader(infile)
        header = next(reader)
        all_rows.append(header)

        try:
            gene_col_idx = header.index('gene_symbol')
            variant_col_idx = header.index('mut_hgvs')
        except ValueError as e:
            print(f"❌ 表头中未找到指定列：{e}")
            print(f"当前表头：{header}")
            return

        for row_idx, row in enumerate(reader, start=1):
            if len(row) < max(gene_col_idx, variant_col_idx) + 1:
                print(f"⚠️ 第{row_idx}行数据不完整，跳过")
                all_rows.append(row + ['', ''])
                continue

            gene_symbol = row[gene_col_idx].strip()
            mut_hgvs = row[variant_col_idx].strip()

            if not gene_symbol or not mut_hgvs:
                print(f"⚠️ 第{row_idx}行基因/突变位点为空，跳过")
                all_rows.append(row + ['', ''])
                continue

            cache_key = (mut_hgvs, gene_symbol)
            unique_combinations[cache_key].append(row_idx)
            all_rows.append(row)

    processed_results = {}
    total_unique = len(unique_combinations)
    print(f"\n开始处理 {total_unique} 个唯一变异组合...")

    for idx, (cache_key, row_indices) in enumerate(unique_combinations.items(), start=1):
        mut_hgvs, gene_symbol = cache_key
        print(f"\n[{idx}/{total_unique}] 推理：{gene_symbol} - {mut_hgvs}")

        try:
            model_generated, final_result = classify_variant_oncogenicity(
                gene=gene_symbol,
                variant=mut_hgvs,
                model=model,
                tokenizer=tokenizer
            )
            processed_results[cache_key] = (model_generated, final_result)
            print(f"✅ 结果：model_generated={model_generated} | final_result={final_result}")
        except Exception as e:
            print(f"❌ 推理失败：{e}")
            processed_results[cache_key] = ("推理出错", "未生成有效结果")

    output_header = header + ['model_generated', 'final_result']
    with open(output_file, 'w', encoding='utf-8', newline='') as outfile:
        writer = csv.writer(outfile)
        writer.writerow(output_header)

        for row_idx, row in enumerate(all_rows):
            if row_idx == 0:
                continue

            if len(row) < max(gene_col_idx, variant_col_idx) + 1:
                writer.writerow(row + ['', ''])
                continue

            gene_symbol = row[gene_col_idx].strip()
            mut_hgvs = row[variant_col_idx].strip()
            cache_key = (mut_hgvs, gene_symbol)

            if cache_key in processed_results:
                model_generated, final_result = processed_results[cache_key]
                writer.writerow(row + [model_generated, final_result])
            else:
                writer.writerow(row + ['', ''])

    print(f"\n🎉 所有数据处理完成！结果已保存至：{output_file}")

# ===================== 4. 主函数（完全不变） =====================
if __name__ == "__main__":
    INPUT_FILE = os.environ["INPUT_CSV"]
    OUTPUT_FILE = "sop_biomedlm.csv"
    process_94variants(input_file=INPUT_FILE, output_file=OUTPUT_FILE)