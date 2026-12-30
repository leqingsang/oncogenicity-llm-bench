# Adapted study script. Run in a fresh working directory. See scripts/inference/README.md.
import os
import csv
import re
import requests
from collections import defaultdict

# 调用大模型
def ollama_generate_by_api(prompt):
    response = requests.post(
        url=os.getenv("OLLAMA_URL","http://localhost:11434/api/generate"),
        json={
            "model": os.getenv("OLLAMA_MODEL","qwen3:8b"),
            "prompt": prompt,
            "stream": False
        }
    )
    res = response.json()['response']
    return res

# 从文件中读取数据并处理
def process_file(input_file, output_file):
    all_rows = []
    unique_combinations = defaultdict(list)
    
    # 第一步：读取所有数据，收集唯一组合（包含Oncogenic_effect）
    with open(input_file, 'r', encoding='utf-8') as infile:
        reader = csv.reader(infile)
        header = next(reader)
        all_rows.append(header)
        
        for row_idx, row in enumerate(reader, start=1):
            mut_hgvs = row[3]
            gene_symbol = row[1]
            
            # 缓存键包含三个字段，但qs仍保持不变
            cache_key = (mut_hgvs, gene_symbol)
            
            unique_combinations[cache_key].append(row_idx)
            all_rows.append(row)
    
    # 第二步：处理所有唯一组合（qs保持原格式）
    processed_results = {}
    total_unique = len(unique_combinations)
    print(f"开始处理 {total_unique} 个唯一组合...")
    
    with open(output_file, 'w', encoding='utf-8', newline='') as unique_file:
        unique_writer = csv.writer(unique_file)
        unique_writer.writerow(['mut_hgvs', 'gene_symbol', 'result', 'think'])  # 新增列
        
        for idx, (cache_key, row_indices) in enumerate(unique_combinations.items(), start=1):
            mut_hgvs, gene_symbol= cache_key  # 解包三个字段
            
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
            **OUTPUT INSTRUCTION (STRICT):** Only output in the exact format: Classification: [oncogenic/likely oncogenic/VUS/likely benign/benign]; Score: [total score as integer]; Criteria: [comma-separated list of applicable criteria codes, e.g., OS1,OM2,OP1]. No additional text.
            """

            response = ollama_generate_by_api(prompt)

            # 结果提取逻辑保持不变
            think_pattern = re.compile(r'<think>(.*?)</think>', re.DOTALL)
            result_pattern = re.compile(r'</think>\s*(.*)', re.DOTALL)
            
            think_match = think_pattern.search(response)
            result_match = result_pattern.search(response)
            
            think = think_match.group(1).strip() if think_match else "No think provided"
            result = result_match.group(1).strip() if result_match else "No result provided"
            
            result = re.sub(r'\s+', ' ', result).strip()
            think = re.sub(r'\s+', ' ', think).strip()
            
            processed_results[cache_key] = (result, think)
            print(f'已处理 {idx}/{total_unique}: {cache_key}, result:{result}')
            
            # 唯一结果文件中加入Oncogenic_effect列
            unique_writer.writerow([mut_hgvs, gene_symbol, result, think])

# 调用函数
input_file = os.environ["INPUT_CSV"]
output_file = "all_sop_qwen.csv"
process_file(input_file, output_file)
    