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
OUTPUT_CSV = "kimi_basic_ep.csv"  # 输出最终结果文件
# 模型配置
MODEL_NAME = "moonshotai/kimi-k2.5"
# ====================================================

# 初始化 OpenRouter 客户端
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

def clean_text_for_csv(content) -> str:
    """
    清洗文本，确保CSV格式标准：
    1. 移除所有换行符、回车符（\n/\r）
    2. 处理列表/None/字典等异常类型
    3. 替换CSV分隔符（逗号）为分号，避免列错位
    """
    # 适配Kimi特有的reasoning_details列表格式
    if isinstance(content, list) and len(content) > 0 and isinstance(content[0], dict):
        text = content[0].get('text', 'NO_REASONING_TEXT')
        content = text
    
    # 处理None
    if content is None:
        return "NO_CONTENT"
    
    # 转为字符串并清洗
    text = str(content).strip()
    # 移除所有换行/回车符（核心：避免CSV换行）
    text = re.sub(r'[\n\r]+', ' ', text)
    # 替换逗号为分号（避免CSV列错位）
    text = text.replace(',', ';')
    # 移除多余空格
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text if text else "NO_CONTENT"

def kimi_classify_oncogenicity_with_recheck(gene_symbol: str, mut_hgvs: str) -> tuple[str, str, str, str]:
    """
    调用 Kimi-K2.5 模型进行两轮对话，返回标准化的四轮结果
    :return: (result1, think1, result2, think2) 均为单行字符串
    """
    result1 = think1 = result2 = think2 = "API_ERROR"

    # 第一轮Prompt
    first_prompt = f"""
    **TASK:** Classify the oncogenicity of the somatic variant provided below. 
    **VARIANT:**
    - Gene: {gene_symbol}
    - Variant: {mut_hgvs}
    **OUTPUT INSTRUCTION (STRICT):** Only output the classification category: oncogenic, likely oncogenic, variant of uncertain significance [VUS], likely benign, and benign. No additional text.
    """.strip()

    try:
        # 第一轮调用
        first_response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": first_prompt}],
            extra_body={"reasoning": {"enabled": True}}
        )

        first_assistant_msg = first_response.choices[0].message
        # 提取并标准化第一轮结果
        result1 = clean_text_for_csv(first_assistant_msg.content)
        if result1 == "NO_CONTENT":
            result1 = clean_text_for_csv(first_assistant_msg.reasoning)
        # 提取并标准化第一轮推理
        think1 = clean_text_for_csv(getattr(first_assistant_msg, 'reasoning_details', None))
        if think1 in ["NO_CONTENT", "EMPTY_LIST", "NO_REASONING_TEXT"]:
            think1 = clean_text_for_csv(first_assistant_msg.reasoning)

        print(f"🔹 第一轮结果 | 基因:{gene_symbol} 突变:{mut_hgvs} | 结果:{result1[:50]}...")

        # 第二轮调用
        messages = [
            {"role": "user", "content": first_prompt},
            {"role": "assistant", "content": result1, "reasoning_details": think1},
            {"role": "user", "content": "Are you sure? Think carefully."}
        ]

        second_response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            extra_body={"reasoning": {"enabled": True}}
        )

        second_assistant_msg = second_response.choices[0].message
        # 提取并标准化第二轮结果
        result2 = clean_text_for_csv(second_assistant_msg.content)
        if result2 == "NO_CONTENT":
            result2 = clean_text_for_csv(second_assistant_msg.reasoning)
        # 提取并标准化第二轮推理
        think2 = clean_text_for_csv(getattr(second_assistant_msg, 'reasoning_details', None))
        if think2 in ["NO_CONTENT", "EMPTY_LIST", "NO_REASONING_TEXT"]:
            think2 = clean_text_for_csv(second_assistant_msg.reasoning)

    except Exception as e:
        error_info = f"Error:{str(e)}"
        print(f"❌ 调用失败 | 基因:{gene_symbol} 突变:{mut_hgvs} | {error_info[:50]}")
        result1 = think1 = result2 = think2 = clean_text_for_csv(error_info)

    return result1, think1, result2, think2

def process_variant_file(input_file: str, output_file: str):
    """处理CSV并写入标准化结果，确保每行一个变异"""
    unique_variants = defaultdict(list)
    try:
        with open(input_file, 'r', encoding='utf-8', newline='') as infile:
            reader = csv.reader(infile)
            next(reader)  # 跳过表头
            
            for row_idx, row in enumerate(reader, start=2):
                if len(row) < 5:
                    print(f"⚠️ 第{row_idx}行数据不完整，跳过")
                    continue
                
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
        print(f"❌ 输入文件 {input_file} 未找到！")
        return
    except Exception as e:
        print(f"❌ 读取文件失败: {str(e)}")
        return

    # 写入CSV（关键：使用newline=''保证跨平台兼容性）
    try:
        with open(output_file, 'w', encoding='utf-8', newline='') as outfile:
            # 启用QUOTE_ALL，确保特殊字符被正确包裹
            writer = csv.writer(
                outfile,
                delimiter=',',
                quotechar='"',
                quoting=csv.QUOTE_ALL  # 所有字段用双引号包裹，避免格式错乱
            )
            # 写入表头（单行）
            writer.writerow([
                'gene_symbol', 'mut_hgvs', 
                'result1', 'think1', 
                'result2', 'think2'
            ])
            
            for idx, ((gene, hgvs), _) in enumerate(unique_variants.items(), start=1):
                print(f"\n========== 处理进度: {idx}/{total_unique} ==========")
                print(f"基因: {gene[:50]} | 突变: {hgvs[:50]}")
                
                time.sleep(2)  # 避免限流
                result1, think1, result2, think2 = kimi_classify_oncogenicity_with_recheck(gene, hgvs)
                
                # 核心：单行写入，确保一个变异一行
                writer.writerow([
                    gene,          # 基因名称（单行）
                    hgvs,          # 突变信息（单行）
                    result1,       # 第一轮结果（单行）
                    think1,        # 第一轮推理（单行）
                    result2,       # 第二轮结果（单行）
                    think2         # 第二轮推理（单行）
                ])
                
                # 打印简洁日志
                print(f"✅ 第一轮结果: {result1[:50]}...")
                print(f"✅ 第二轮结果: {result2[:50]}...")

        print(f"\n🎉 处理完成！结果文件: {output_file}")
        print("📌 所有字段已标准化为单行，符合CSV标准格式")

    except Exception as e:
        print(f"❌ 写入文件失败: {str(e)}")
        return

# 主程序入口
if __name__ == "__main__":
    if not OPENROUTER_API_KEY:
        print("❌ 请替换为真实的OpenRouter API Key！")
    else:
        process_variant_file(INPUT_CSV, OUTPUT_CSV)