# Adapted study script. Run in a fresh working directory. See scripts/inference/README.md.
import os
import csv
from collections import defaultdict
from openai import OpenAI
import time
import re

# ===================== 核心配置 =====================

OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]
# 输入/输出文件配置
INPUT_CSV = os.environ["INPUT_CSV"]
OUTPUT_CSV = "deepseek_v3.2_ep_sop.csv"  # 输出结果文件
# DeepSeek-V3.2 模型配置
MODEL_NAME = "deepseek/deepseek-v3.2"
# ====================================================

# 初始化 OpenRouter 客户端
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

def clean_text_for_csv(content) -> str:
    """
    清洗文本确保CSV标准格式：
    1. 移除所有换行/回车符，转为单行
    2. 替换逗号为分号避免列错位
    3. 处理None/列表/字典等异常类型
    """
    # 适配DeepSeek的reasoning_details列表格式
    if isinstance(content, list) and len(content) > 0 and isinstance(content[0], dict):
        text = content[0].get('text', 'NO_REASONING_TEXT')
        content = text
    
    # 处理空值
    if content is None:
        return "NO_CONTENT"
    
    # 统一转为字符串并清洗
    text = str(content).strip()
    text = re.sub(r'[\n\r]+', ' ', text)  # 移除所有换行符（核心）
    text = text.replace(',', ';')         # 替换逗号避免CSV列错位
    text = re.sub(r'\s+', ' ', text).strip()  # 合并多余空格
    
    return text if text else "NO_CONTENT"

def deepseek_classify_oncogenicity_with_recheck(gene_symbol: str, mut_hgvs: str) -> tuple[str, str, str, str]:
    """
    调用 DeepSeek-V3.2 模型进行两轮推理：
    1. 第一轮：基础致癌性分类
    2. 第二轮：追问"Are you sure? Think carefully." 继续推理
    :return: (result1, think1, result2, think2) 均为单行标准化字符串
    """
    # 初始化默认返回值
    result1 = think1 = result2 = think2 = "API_ERROR"

    # ---------------------- 第一轮 API 调用 ----------------------
    first_prompt = f"""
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
    """.strip()

    try:
        # 第一轮调用：开启推理溯源
        first_response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": first_prompt}],
            extra_body={"reasoning": {"enabled": True}},  # 开启推理功能
        )

        # 提取第一轮响应
        first_assistant_msg = first_response.choices[0].message
        
        # 提取并标准化第一轮结果（content为空时用reasoning兜底）
        result1 = clean_text_for_csv(first_assistant_msg.content)
        if result1 == "NO_CONTENT":
            result1 = clean_text_for_csv(getattr(first_assistant_msg, 'reasoning', "NO_REASONING"))
        
        # 提取并标准化第一轮推理过程
        think1 = clean_text_for_csv(getattr(first_assistant_msg, 'reasoning_details', None))
        if think1 in ["NO_CONTENT", "NO_REASONING_TEXT"]:
            think1 = clean_text_for_csv(getattr(first_assistant_msg, 'reasoning', "NO_REASONING"))

        print(f"🔹 第一轮结果 | 基因:{gene_symbol[:30]} | 结果:{result1[:50]}...")

        # ---------------------- 第二轮 API 调用 ----------------------
        # 构造包含第一轮推理的上下文（保留reasoning_details）
        messages = [
            {"role": "user", "content": first_prompt},
            {
                "role": "assistant",
                "content": result1,
                "reasoning_details": getattr(first_assistant_msg, 'reasoning_details', None)  # 原样传递推理细节
            },
            {"role": "user", "content": "Are you sure? Think carefully."}
        ]

        # 第二轮调用：基于历史推理继续思考
        second_response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            extra_body={"reasoning": {"enabled": True}}
        )

        # 提取第二轮响应
        second_assistant_msg = second_response.choices[0].message
        
        # 提取并标准化第二轮结果
        result2 = clean_text_for_csv(second_assistant_msg.content)
        if result2 == "NO_CONTENT":
            result2 = clean_text_for_csv(getattr(second_assistant_msg, 'reasoning', "NO_REASONING"))
        
        # 提取并标准化第二轮推理过程
        think2 = clean_text_for_csv(getattr(second_assistant_msg, 'reasoning_details', None))
        if think2 in ["NO_CONTENT", "NO_REASONING_TEXT"]:
            think2 = clean_text_for_csv(getattr(second_assistant_msg, 'reasoning', "NO_REASONING"))

    except Exception as e:
        error_info = f"Error: {str(e)}"
        print(f"❌ 调用DeepSeek失败 | 基因:{gene_symbol[:30]} | {error_info[:50]}")
        result1 = think1 = result2 = think2 = clean_text_for_csv(error_info)

    # 返回两轮结果（均为单行）
    return result1, think1, result2, think2

def process_variant_file(input_file: str, output_file: str):
    """处理CSV文件，调用DeepSeek-V3.2，输出标准化结果（每行一个变异）"""
    unique_variants = defaultdict(list)
    
    # 第一步：读取并去重突变组合
    try:
        with open(input_file, 'r', encoding='utf-8', newline='') as infile:
            reader = csv.reader(infile)
            next(reader)  # 跳过表头
            
            for row_idx, row in enumerate(reader, start=2):
                if len(row) < 5:
                    print(f"⚠️ 第{row_idx}行数据不完整，跳过")
                    continue
                
                # 清洗输入数据，避免格式问题
                gene_symbol = clean_text_for_csv(row[1])
                mut_hgvs = clean_text_for_csv(row[3])
                
                if not gene_symbol or not mut_hgvs:
                    print(f"⚠️ 第{row_idx}行基因/突变为空，跳过")
                    continue
                
                unique_variants[(gene_symbol, mut_hgvs)].append(row_idx)

        total_unique = len(unique_variants)
        if total_unique == 0:
            print("⚠️ 未找到有效突变组合，程序退出")
            return
        print(f"\n🔍 共识别到 {total_unique} 个唯一突变组合")

    except FileNotFoundError:
        print(f"❌ 输入文件 {input_file} 未找到，请检查路径！")
        return
    except Exception as e:
        print(f"❌ 读取输入文件失败: {str(e)}")
        return

    # 第二步：调用模型并写入标准化CSV
    try:
        with open(output_file, 'w', encoding='utf-8', newline='') as outfile:
            # 启用全字段引号包裹，确保CSV格式绝对标准
            writer = csv.writer(
                outfile,
                delimiter=',',
                quotechar='"',
                quoting=csv.QUOTE_ALL
            )
            # 写入表头（单行）
            writer.writerow([
                'gene_symbol', 'mut_hgvs', 
                'result1', 'think1', 
                'result2', 'think2'
            ])
            
            # 遍历处理每个唯一突变
            for idx, ((gene, hgvs), _) in enumerate(unique_variants.items(), start=1):
                print(f"\n========== 处理进度: {idx}/{total_unique} ==========")
                print(f"基因: {gene[:50]} | 突变: {hgvs[:50]}")
                
                # 延迟避免限流
                time.sleep(2)
                
                # 调用DeepSeek模型获取两轮结果
                result1, think1, result2, think2 = deepseek_classify_oncogenicity_with_recheck(gene, hgvs)
                
                # 单行写入，确保一个变异一行
                writer.writerow([
                    gene, hgvs,
                    result1, think1,
                    result2, think2
                ])
                
                # 打印简洁日志
                print(f"✅ 第一轮结果: {result1[:50]}...")
                print(f"✅ 第二轮结果: {result2[:50]}...")

        print(f"\n🎉 所有突变处理完成！结果文件：{output_file}")
        print("📌 输出格式：标准CSV，每行一个变异，所有字段单行显示")

    except Exception as e:
        print(f"❌ 写入输出文件失败: {str(e)}")
        return

# 主程序入口
if __name__ == "__main__":
    # 检查API Key是否替换
    if not OPENROUTER_API_KEY:
        print("❌ 请先替换代码中的 OPENROUTER_API_KEY 为你的真实密钥！")
    else:
        process_variant_file(INPUT_CSV, OUTPUT_CSV)