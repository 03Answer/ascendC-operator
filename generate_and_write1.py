# Using LLM to generate code and output it to file
from utils.utils import get_client
from config import temperature, num_completions, max_tokens, top_p
from dataset import dataset, category2exampleop
import os
from prompt_generators.prompt_registry import PROMPT_REGISTRY 
from config import temperature, top_p
import importlib
import argparse
import time
from utils.evaluation_utils import eval_single  

def get_one_generation(prompt, client, out_dir, op, model, language):
    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant"},
                    {"role": "user", "content": prompt},
                ],
                stream=True,
                temperature=temperature,
                n=num_completions,
                # max_tokens=max_tokens,
                top_p=top_p,
            )
            reasoning_content = ""  # 完整思考过程
            answer_content = ""  # 完整回复
            is_answering = False  # 是否进入回复阶段
            for chunk in response:
                delta = chunk.choices[0].delta
                # 只收集思考内容
                if hasattr(delta, "reasoning_content") and delta.reasoning_content is not None:
                    reasoning_content += delta.reasoning_content
                # 收到content，开始进行回复
                if hasattr(delta, "content") and delta.content:
                    if not is_answering:
                        is_answering = True
                    answer_content += delta.content
            
            return reasoning_content, answer_content  # 成功后退出循环
        except Exception as e:
            print(f"API call failed for {op} (attempt {attempt+1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
            else:
                raise  # 如果达到最大重试次数，抛出异常
    return "failed", "failed"

def generate_and_write_single(prompt, client, out_dir, op, model, language):
    #print("IIIIINNNNNNNNNNNNNNN")
    reasoning_content, answer_content = get_one_generation(prompt, client, out_dir, op, model, language)
    
    try:
        tmp_result = eval_single(answer_content, op, language)
        print("resultok")
    except Exception as e:
        print(f"[ERROR] {op} 编译检测失败: {e}")
        tmp_result['compiled']=False
        tmp_result['compile_info']=str(e)
    compile_success = tmp_result['compiled']
    max_retries = 8
    
    for attempts in range(max_retries):
        if compile_success:
            break
        reasoning_content, answer_content = get_one_generation(prompt + " . You have made some terrible mistakes that make your code cannot be compiled! Check your Compiling info carefully! Here's your compile info: " + tmp_result["compile_info"], client, out_dir, op, model, language)
        try:
            tmp_result = eval_single(answer_content, op, language)
        except Exception as e:
            print(f"[ERROR] {op} 编译检测失败: {e}")
            tmp_result['compiled']=False
            tmp_result['compile_info']=str(e)
        compile_success = tmp_result['compiled']
    
    #print("fuck you")
    if reasoning_content != '':
        with open(os.path.join(out_dir, f'{op}_cot.txt'), 'w') as out_file:
            out_file.write(reasoning_content)
    with open(os.path.join(out_dir, f'{op}.txt'), 'w') as out_file:
        out_file.write(answer_content)

def generate_prompt(language, strategy_name, op):
    if language not in PROMPT_REGISTRY or strategy_name not in PROMPT_REGISTRY[language]:
        try:
            importlib.import_module(f"prompt_generators.{language}_{strategy_name}")
        except ImportError as e:
            raise ValueError(f"Unsupported language/platform: {language} (module not found)") from e

    strategy = PROMPT_REGISTRY[language][strategy_name]
    return strategy.generate(op)

def generate_and_write(out_dir, language, model, op_tested, strategy):
    print("in gandwrite")
    for i in range(len(op_tested)):
        op = op_tested[i]
        print(f'[INFO] Generate kernel for op {op}, strategy is {strategy}')
        prompt = generate_prompt(language, strategy, op)
        client = get_client(model)
        if os.path.exists(os.path.join(out_dir, f'{op}.txt')):
            print(f"[INFO] Already generated at {out_dir}/{op}.txt, skip")
            continue
        generate_and_write_single(prompt, client, out_dir, op, model, language)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run model evaluation with specified parameters.")

    parser.add_argument('--runs', type=int, default=1, help='Number of runs.')
    parser.add_argument('--model', type=str, default='deepseek-chat', help='Model name.')
    parser.add_argument('--language', type=str, default='cuda', help='Language to use.')
    parser.add_argument('--strategy', type=str, default='add_shot', help='Strategy type.')
    parser.add_argument('--categories', nargs='+', default=['activation'], help='List of categories.')
    parser.add_argument('--output', type=str, default=None, help='Custom output directory name (e.g., r0). If provided, overrides the run numbering and runs only once.')

    args = parser.parse_args()

    runs = args.runs
    model = args.model
    language = args.language
    strategy = args.strategy
    categories = args.categories

    print(f"Runs: {runs}")
    print(f"Model: {model}")
    print(f"Language: {language}")
    print(f"Strategy: {strategy}")
    print(f"Categories: {categories}")

    op_tested = list(dataset.keys())
    if categories != ['all']:
        op_tested = [op for op in op_tested if dataset[op]['category'] in categories]

    if '/' in model:
        # processing openrouter model
        model_name = model.split('/')[1]
    else:
        model_name = model

    for run in range(runs):
        print ("in runs")
        if args.output:
            out_dir = f'output/{language}/{strategy}/{temperature}-{top_p}/{model_name}/{args.output}'
            runs = 1  # Only run once if output is specified
        else:
            out_dir = f'output/{language}/{strategy}/{temperature}-{top_p}/{model_name}/run{run}'
        os.makedirs(out_dir, exist_ok=True)
        generate_and_write(out_dir, language, model, op_tested, strategy)
    
    

