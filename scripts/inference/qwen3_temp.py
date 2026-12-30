# Adapted study script. Run in a fresh working directory. See scripts/inference/README.md.
import os
import csv
from collections import defaultdict
from openai import OpenAI

# 初始化 OpenRouter 客户端
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    # 请替换为你自己的 OpenRouter API Key
    api_key=os.environ["OPENROUTER_API_KEY"],
)

# 调用 OpenRouter 大模型（新增temperature参数，支持动态传入）
def openrouter_generate_by_api(prompt, model_name, temperature):
    try:
        completion = client.chat.completions.create(
            extra_headers={},
            extra_body={},
            model=model_name,  # 动态传入模型名称
            temperature=temperature,  # 新增：温度参数
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )
        res = completion.choices[0].message.content.strip()
        return res
    except Exception as e:
        print(f"调用 {model_name} (温度={temperature}) 出错: {str(e)}")
        return "API_ERROR"

# 处理单个组合的逻辑（扩展为支持：模型+提示词+温度）
def process_single_combination(input_file, output_file, model_name, prompt_type, temperature):
    unique_combinations = defaultdict(list)
    
    # 第一步：读取CSV，收集唯一的(mut_hgvs, gene_symbol)组合
    with open(input_file, 'r', encoding='utf-8') as infile:
        reader = csv.reader(infile)
        next(reader)  # 跳过表头
        
        for row_idx, row in enumerate(reader, start=1):
            mut_hgvs = row[3]       # 第4列：基因突变HGVS格式
            gene_symbol = row[1]    # 第2列：基因名称
            cache_key = (mut_hgvs, gene_symbol)
            unique_combinations[cache_key].append(row_idx)
    
    # 第二步：构造对应类型的提示词
    if prompt_type == "basic":
        prompt_template = """
        **TASK:** Classify the oncogenicity of the somatic variant provided below. 
        **VARIANT:**
        - Gene: {gene_symbol}
        - Variant: {mut_hgvs}
        **OUTPUT INSTRUCTION (STRICT):** Only output one of the following classification categories, with no additional text: 
        oncogenic, likely oncogenic, variant of uncertain significance [VUS], likely benign, benign.
        """
    elif prompt_type == "sop":
        prompt_template = """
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
    else:
        print(f"无效的提示词类型：{prompt_type}")
        return
    
    # 第三步：调用模型处理并输出结果
    total_unique = len(unique_combinations)
    print(f"\n===== 开始处理【模型：{model_name} | 提示词：{prompt_type} | 温度：{temperature}】，共 {total_unique} 个唯一组合 =====")
    
    with open(output_file, 'w', encoding='utf-8', newline='') as unique_file:
        unique_writer = csv.writer(unique_file)
        unique_writer.writerow(['mut_hgvs', 'gene_symbol', 'result', 'think'])
        
        for idx, (cache_key, row_indices) in enumerate(unique_combinations.items(), start=1):
            mut_hgvs, gene_symbol = cache_key
            # 填充提示词模板
            prompt = prompt_template.format(gene_symbol=gene_symbol, mut_hgvs=mut_hgvs)
            
            # 调用模型（传入温度参数）
            response = openrouter_generate_by_api(prompt, model_name, temperature)
            
            # 结果赋值
            result = response
            think = response
            
            print(f'进度 {idx}/{total_unique}: {cache_key}, result:{result[:50]}...')  # 截断输出避免过长
            unique_writer.writerow([mut_hgvs, gene_symbol, result, think])
    
    print(f"===== 处理完成！结果已保存到: {output_file} =====")

# 主函数：遍历所有组合（模型+提示词+温度）
if __name__ == "__main__":
    # 基础配置
    input_file = os.environ["INPUT_CSV"]
    
    # 定义需要遍历的所有维度
    #temperatures = [0, 0.2, 0.4, 0.6, 0.8, 1.0]  # 6种温度
    temperatures = [1.0]
    #prompt_types = ["basic", "sop"]               # 2种提示词
    prompt_types = ["sop"]
    model_configs = [                             # 2个模型
        #{"model_name": "qwen/qwen3-14b", "param": "14b"},
        {"model_name": "qwen/qwen3-32b", "param": "32b"}
    ]
    
    # 全量遍历所有组合
    for model_cfg in model_configs:
        for prompt_type in prompt_types:
            for temp in temperatures:
                # 生成输出文件名（按要求格式化：qwen3_14b_basic_0.csv 等）
                temp_suffix = str(temp).replace('.', '')  # 0.2 → 2，1.0 → 10 → 处理为1
                if temp_suffix == "10":
                    temp_suffix = "1"
                output_file = f"qwen3_{model_cfg['param']}_{prompt_type}_{temp_suffix}.csv"
                
                # 执行当前组合的处理
                process_single_combination(
                    input_file=input_file,
                    output_file=output_file,
                    model_name=model_cfg["model_name"],
                    prompt_type=prompt_type,
                    temperature=temp
                )
    
    print("\n所有组合处理完成！")