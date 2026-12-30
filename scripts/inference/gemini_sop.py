# Adapted study script. Run in a fresh working directory. See scripts/inference/README.md.
import os
import csv
import re
import requests
import time
import json
from collections import defaultdict

API_KEY = os.environ["API_KEY"]
API_URL = os.environ["API_URL"]

# 核心配置
MAX_RETRIES = 5          # 单个请求最大重试次数
RETRY_DELAY = 8          # 重试间隔（秒，指数递增）
REQUEST_DELAY = 3        # 每个请求之间的间隔（减轻服务器压力）
PROGRESS_FILE = "gemini3_pro_sop_progress.json"  # 进度保存文件
ERROR_FILE = "gemini3_pro_sop_error_records.csv"       # 错误样本记录文件

# ===================== 进度保存/加载功能 =====================
def save_progress(processed_results):
    """保存已处理的进度，避免重复处理"""
    try:
        with open(PROGRESS_FILE, 'w', encoding='utf-8') as f:
            # 将tuple键转为字符串（JSON不支持tuple）
            save_data = {f"{k[0]}||{k[1]}": v for k, v in processed_results.items()}
            json.dump(save_data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"保存进度失败：{e}")

def load_progress():
    """加载已处理的进度"""
    try:
        with open(PROGRESS_FILE, 'r', encoding='utf-8') as f:
            save_data = json.load(f)
        # 恢复原格式
        processed_results = {}
        for key_str, value in save_data.items():
            mut_hgvs, gene_symbol = key_str.split("||")
            processed_results[(mut_hgvs, gene_symbol)] = value
        return processed_results
    except FileNotFoundError:
        return {}
    except Exception as e:
        print(f"加载进度失败：{e}")
        return {}

# ===================== 错误样本记录 =====================
def record_error(mut_hgvs, gene_symbol, error_info):
    """记录处理失败的样本"""
    try:
        with open(ERROR_FILE, 'a', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            # 首次写入时添加表头
            import os
            if os.path.getsize(ERROR_FILE) == 0:
                writer.writerow(['mut_hgvs', 'gene_symbol', 'error_info'])
            writer.writerow([mut_hgvs, gene_symbol, error_info])
    except Exception as e:
        print(f"记录错误样本失败：{e}")

# ===================== 带重试机制的API调用函数 =====================
def gpt51_generate_by_api(prompt):
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": API_KEY 
    }
    data = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": prompt
                    }
                ]
            }
        ]
    }
    
    # 重试循环
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.post(
                url=API_URL,
                headers=headers,
                json=data,
                timeout=300,  
                allow_redirects=False  
            )
            response.raise_for_status()  
            res = response.json()
            
            # 适配gemini API的响应格式（修正原代码的解析逻辑）
            if "candidates" not in res or len(res["candidates"]) == 0:
                print(f"响应格式异常：无candidates字段，完整响应：{res}")
                return "format_error"
            
            candidate = res["candidates"][0]
            if "content" not in candidate or "parts" not in candidate["content"]:
                print(f"响应格式异常：content/parts字段缺失，完整响应：{res}")
                return "format_error"
            
            # 提取文本内容
            text_content = candidate["content"]["parts"][0].get("text", "").strip()
            if not text_content:
                print(f"响应无有效文本，完整响应：{res}")
                return "no_content"
            
            return text_content  # 确保返回字符串
        
        except requests.exceptions.RequestException as e:
            error_msg = f"第 {attempt+1}/{MAX_RETRIES} 次调用失败：{e}"
            print(error_msg)
            if hasattr(e, 'response') and e.response is not None:
                error_detail = f"错误状态码：{e.response.status_code}，响应体：{e.response.text[:200]}"
                print(error_detail)
                error_msg += f" | {error_detail}"
            
            # 最后一次重试失败，返回错误标记
            if attempt == MAX_RETRIES - 1:
                return "api_error"
            
            # 指数退避重试
            time.sleep(RETRY_DELAY * (attempt + 1))
    
    return "api_error"  

# ===================== 带进度保存的业务逻辑 =====================
def process_file(input_file, output_file):
    all_rows = []
    unique_combinations = defaultdict(list)
    
    with open(input_file, 'r', encoding='utf-8') as infile:
        reader = csv.reader(infile)
        header = next(reader)
        all_rows.append(header)
        
        for row_idx, row in enumerate(reader, start=1):
            mut_hgvs = row[3]
            gene_symbol = row[1]
            cache_key = (mut_hgvs, gene_symbol)
            unique_combinations[cache_key].append(row_idx)
            all_rows.append(row)
    
    processed_results = load_progress()
    total_unique = len(unique_combinations)
    processed_count = len(processed_results)
    remaining_count = total_unique - processed_count
    print(f"开始处理 {total_unique} 个唯一组合（已处理 {processed_count} 个，剩余 {remaining_count} 个）...")
    
    # 打开输出文件（追加模式，避免覆盖已处理内容）
    with open(output_file, 'a', encoding='utf-8', newline='') as unique_file:
        unique_writer = csv.writer(unique_file)
        # 首次写入时添加表头
        import os
        if os.path.getsize(output_file) == 0:
            unique_writer.writerow(['mut_hgvs', 'gene_symbol', 'result', 'think'])
        
        for idx, (cache_key, row_indices) in enumerate(unique_combinations.items(), start=1):
            mut_hgvs, gene_symbol = cache_key  
            
            # 跳过已处理的样本
            if cache_key in processed_results:
                print(f"跳过已处理 {idx}/{total_unique}: {cache_key}")
                continue
            
            # ========== 保证prompt与原代码一字不差 ==========
            prompt = f"""
            **TASK:** Classify the oncogenicity of the somatic variant based on the ClinGen/CGC/VICC SOP guidelines. Evaluate the variant using the 17 criteria below, assign scores, calculate the total score considering all exclusion rules, and assign the category.  
            **VARIANT:**  
            - Gene: {gene_symbol}  
            - Variant: {mut_hgvs}  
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
                - OVS1: Null variant (nonsense, frameshift, canonical ±1 or 2 splice sites, initiation codon, single-exon or multiexon deletion) in a bona fide tumor suppressor gene. (8) 
                - OS1: Same amino acid change as a previously established oncogenic variant (using this standard) regardless of nucleotide change. Example: Val→Leu caused by either G>C or G>T in the same codon. (4)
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
            **OUTPUT INSTRUCTION (STRICT):** Only output in the exact format: Classification: [oncogenic/likely oncogenic/VUS/likely benign/benign]; Score: [total score as integer]; Criteria: [comma-separated list of applicable criteria codes, e.g., OS1,OM2,OP1]. No additional text.
            """
            # ========== prompt结束 ==========

            # 调用带重试机制的API函数
            response = gpt51_generate_by_api(prompt)
            # 清洗文本（去除多余空格，即使是错误标记也不影响）
            result = re.sub(r'\s+', ' ', response).strip()
            think = re.sub(r'\s+', ' ', response).strip()
            
            # 记录结果
            processed_results[cache_key] = (result, think)
            print(f'已处理 {idx}/{total_unique}: {cache_key}, result:{result}')
            unique_writer.writerow([mut_hgvs, gene_symbol, result, think])
            
            # 保存进度（每处理一个就保存，防止中断丢失）
            save_progress(processed_results)
            
            # 记录错误样本（便于后续处理）
            if result in ["api_error", "format_error", "no_content"]:
                record_error(mut_hgvs, gene_symbol, result)
            
            # 请求限流：每个请求之间间隔指定时间，减轻服务器压力
            time.sleep(REQUEST_DELAY)

# ===================== 执行任务 =====================
if __name__ == "__main__":
    input_file = os.environ["INPUT_CSV"]
    output_file = "gemini3_pro_sop.csv"
    process_file(input_file, output_file)
    print("\n任务执行完成！结果已保存到:", output_file)
    print("错误样本记录到:", ERROR_FILE)
    print("进度文件:", PROGRESS_FILE)