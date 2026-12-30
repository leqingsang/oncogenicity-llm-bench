# Adapted study script. Run in a fresh working directory. See scripts/inference/README.md.
import os
import csv
import re
import requests
from collections import defaultdict


API_KEY = os.environ["API_KEY"]
API_URL = os.environ["API_URL"]

# 调用 GPT-5.1 API（Messages 模式，按实际响应格式解析）
def gpt51_generate_by_api(prompt):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    data = {
        "model": "gpt-5.1",
        "messages": [
            {
                "role": "user",
                "content": prompt  # 保持原 prompt 不变
            }
        ],
        "max_tokens": 100
    }
    
    try:
        response = requests.post(url=API_URL, headers=headers, json=data, timeout=30)
        response.raise_for_status()  # 抛出 HTTP 错误（401/429等）
        res = response.json()
        
        # 关键：按实际响应格式提取文本（content 是数组，取第一个元素的 text 字段）
        if "content" not in res or not isinstance(res["content"], list) or len(res["content"]) == 0:
            print(f"响应格式异常：content 字段无效，完整响应：{res}")
            return "format_error"
        
        # 提取 text 字段（响应中是 {'type': 'text', 'text': '结果'}）
        text_content = res["content"][0].get("text", "").strip()
        if not text_content:
            print(f"响应无有效文本，完整响应：{res}")
            return "no_content"
        
        return text_content  # 确保返回字符串
    
    except requests.exceptions.RequestException as e:
        print(f"API 调用失败：{e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"错误响应：{e.response.text}")
        return "api_error"  # 异常时返回字符串标记，避免 None

# 业务逻辑完全不变（仅调用的函数名对应）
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
    
    processed_results = {}
    total_unique = len(unique_combinations)
    print(f"开始处理 {total_unique} 个唯一组合...")
    
    with open(output_file, 'w', encoding='utf-8', newline='') as unique_file:
        unique_writer = csv.writer(unique_file)
        unique_writer.writerow(['mut_hgvs', 'gene_symbol', 'result', 'think'])
        
        for idx, (cache_key, row_indices) in enumerate(unique_combinations.items(), start=1):
            mut_hgvs, gene_symbol = cache_key  
            
            prompt = f"""
            **TASK:** Classify the oncogenicity of the somatic variant provided below. 
            **VARIANT:**
            - Gene: {gene_symbol}
            - Variant: {mut_hgvs}
            **OUTPUT INSTRUCTION (STRICT):** Only output the classification category: oncogenic, likely oncogenic, variant of uncertain significance [VUS], likely benign, and benign. No additional text.
            """

            # 调用修复后的 API 函数（返回的是字符串）
            response = gpt51_generate_by_api(prompt)
            # 清洗文本（去除多余空格，即使是错误标记也不影响）
            result = re.sub(r'\s+', ' ', response).strip()
            think = re.sub(r'\s+', ' ', response).strip()
            
            processed_results[cache_key] = (result, think)
            print(f'已处理 {idx}/{total_unique}: {cache_key}, result:{result}')
            unique_writer.writerow([mut_hgvs, gene_symbol, result, think])

# 执行任务
input_file = os.environ["INPUT_CSV"]
output_file = "base_gpt5.csv"
process_file(input_file, output_file)