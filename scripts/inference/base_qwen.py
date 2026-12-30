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
            **TASK:** Classify the oncogenicity of the somatic variant provided below. 
            **VARIANT:**
            - Gene: {gene_symbol}
            - Variant: {mut_hgvs}
            **OUTPUT INSTRUCTION (STRICT):** Only output the classification category: oncogenic, likely oncogenic, variant of uncertain significance [VUS], likely benign, and benign. No additional text.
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
output_file = "base_qwen.csv"
process_file(input_file, output_file)
    