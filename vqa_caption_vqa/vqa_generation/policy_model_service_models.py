import os
import json
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

from flask import Flask, request, jsonify
import logging
import time
import argparse
import re
import sys

from PIL import Image

# Add blue V 3b support
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoConfig
# from image_processing_siglip_anyres import SigLIPAnyresImageProcessor
from vllm import ModelRegistry, LLM, SamplingParams
# from blue_v_1_5 import LlavaForConditionalGeneration
# from blue_v_config import BlueVConfig
from vllm.transformers_utils.config import _CONFIG_REGISTRY
# from configuration_bluelm import BlueLMConfig
# _CONFIG_REGISTRY.update({"bluev": BlueVConfig})
# ModelRegistry.register_model("BlueForConditionalGeneration",LlavaForConditionalGeneration)
# ModelRegistry.register_model("BlueVForConditionalGeneration",LlavaForConditionalGeneration)
# AutoImageProcessor.register("siglip", SigLIPAnyresImageProcessor)
# AutoConfig.register("bluelm", BlueLMConfig)





## todo 部署模型 和 job 调度代码
class Model_policy:
    def __init__(self,llm_name="bluelm-3B-sft", parallel_size=1, **kwargs) -> None:
        super(Model_policy).__init__()
        # os.environ['CUDA_VISIBLE_DEVICES'] = '0'
        # os.system('export CUDA_VISIBLE_DEVICES=3')

        # print('init model policy ', os.environ['CUDA_VISIBLE_DEVICES'])
        
        # max_num_seqs = 2048   # 改动0910
        max_num_seqs = 1024
        if llm_name == "llama3-70B-Instruct":
            model_path = "/home/user/data/saved_ckpt/Meta-Llama-3-70B-Instruct/"
            # model_path = "/home/user/data/public_data/PTM/Meta-Llama-3-70B-Instruct"
        elif llm_name == 'qwen2':
            #  model_path = "/home/user/data/saved_ckpt/Qwen2-72B-Instruct/"
            model_path = '/home/user/data/saved_ckpt/Qwen2-72B-math-instruct'
        elif llm_name == "bluelm-3B-sft":
            # model_path = '/home/user/workspace/save_ckpt_for_o1/openr1_default_origin_extend_zh110k_dsv3_20w_dsr1_10w_0225_38w_10epoch_newlongctx/HF_tongyong/HF_9000'
            model_path = '/home/user/data/saved_ckpt/save_ckpt_for_o1/reasoning_switch_math2fdlxr12_general_orig_sft2_15w/HF2/HF_60'
            # model_path = '/home/user/data/saved_ckpt/save_ckpt_for_o1/data_filter_math2fdlxr11_combine_long_short/HF2/HF_1171'
            # model_path = '/home/user/data/saved_ckpt/save_ckpt_for_o1/data_filter_0924lx_combine_long_short/HF2/HF_1171'
            
            tokenizer_path = "/home/user/data/public_data/11085408/common_information/blue_sft_tokenzier/30g_100K_identity_SFT_0313_add_bluethink"
                       # tokenizer_path= '/home/user/data/vivoTokenizer/30g_100K_identity'
            model_type = "blue"
        elif llm_name == "QwQ-32B-Preview":
            model_path = "/home/user/data/model/QwQ-32B-Preview/"
            tokenizer_path = "/home/user/data/model/QwQ-32B-Preview/"
            model_type = 'qwq'
        elif llm_name == "QwQ-32B":
            model_path = "/home/user/data/model/QwQ-32B/"
            tokenizer_path = "/home/user/data/model/QwQ-32B/"    
        elif llm_name == "Qwen2.5-72B-Instruct":
            model_path = "/home/user/data/model/Qwen2.5-72B-Instruct/"
            tokenizer_path = "/home/user/data/model/Qwen2.5-72B-Instruct"
            # model_path = "/home/user/data/model/Qwen2.5-Math-72B-Instruct/"
            # tokenizer_path = "/home/user/data/model/Qwen2.5-Math-72B-Instruct/"
            
            # model_type = 'qwen'
    
        elif llm_name == "Qwen2.5-72B-Instruct":
            model_path = "/home/user/data/model/Qwen2.5-72B-Instruct/"
            tokenizer_path = "/home/user/data/model/Qwen2.5-72B-Instruct"
        elif llm_name == "Llama-3.3-70B-Instruct":
            model_path = "/home/user/data/model/Llama-3.3-70B-Instruct/"
            tokenizer_path = "/home/user/data/model/Llama-3.3-70B-Instruct" 
        elif llm_name == "Qwen2.5-Math-72B-Instruct":
            model_path = "/home/user/data/model/Qwen2.5-Math-72B-Instruct/"
            tokenizer_path = "/home/user/data/model/Qwen2.5-Math-72B-Instruct"  
        elif llm_name == "Qwen2.5-Math-7B-Instruct":
            model_path = "/home/user/data/model/Qwen2.5-Math-7B-Instruct/"
            tokenizer_path = "/home/user/data/model/Qwen2.5-Math-7B-Instruct"            
        elif llm_name == "Qwen2.5-32B-Instruct":
            model_path = "/home/user/data/model/Qwen2.5-32B-Instruct/"
            tokenizer_path = "/home/user/data/model/Qwen2.5-32B-Instruct" 
        elif llm_name == "Qwen2.5-14B-Instruct":
            model_path = "/home/user/data/model/Qwen2.5-14B-Instruct/"
            tokenizer_path = "/home/user/data/model/Qwen2.5-14B-Instruct"     
        elif llm_name == "Qwen2.5-7B-Instruct":
            model_path = "/home/user/data/model/Qwen2.5-7B-Instruct/"
            tokenizer_path = "/home/user/data/model/Qwen2.5-7B-Instruct" 
        elif llm_name == "Qwen2.5-3B-Instruct":
            model_path = "/home/user/data/model/Qwen2.5-3B-Instruct/"
            tokenizer_path = "/home/user/data/model/Qwen2.5-3B-Instruct" 
        elif llm_name == "phi-4":
            model_path = "/home/user/data/model/phi-4/"
            tokenizer_path = "/home/user/data/model/phi-4" 
        elif llm_name == "DeepSeek-R1-Distill-Qwen-1.5B":
            model_path = "/home/user/data/model/DeepSeek-R1-Distill-Qwen-1.5B/"
            tokenizer_path = "/home/user/data/model/DeepSeek-R1-Distill-Qwen-1.5B"
        elif llm_name == "DeepSeek-R1-Distill-Qwen-7B":
            model_path = "/home/user/data/model/DeepSeek-R1-Distill-Qwen-7B/"
            tokenizer_path = "/home/user/data/model/DeepSeek-R1-Distill-Qwen-7B"
        elif llm_name == "DeepSeek-R1-Distill-Llama-8B":
            model_path = "/home/user/data/model/DeepSeek-R1-Distill-Llama-8B/"
            tokenizer_path = "/home/user/data/model/DeepSeek-R1-Distill-Llama-8B"
        elif llm_name == "DeepSeek-R1-Distill-Qwen-14B":
            model_path = "/home/user/data/model/DeepSeek-R1-Distill-Qwen-14B/"
            tokenizer_path = "/home/user/data/model/DeepSeek-R1-Distill-Qwen-14B"
        elif llm_name == "DeepSeek-R1-Distill-Qwen-32B":
            model_path = "/home/user/data/model/DeepSeek-R1-Distill-Qwen-32B/"
            tokenizer_path = "/home/user/data/model/DeepSeek-R1-Distill-Qwen-32B"
        elif llm_name == "DeepSeek-R1-Distill-Qwen-32B-W8A8":
            model_path = "/home/user/data/model/DeepSeek-R1-Distill-Qwen-32B-W8A8/"
            tokenizer_path = "/home/user/data/model/DeepSeek-R1-Distill-Qwen-32B-W8A8"    
        elif llm_name == "DeepSeek-R1-Distill-Llama-70B":
            model_path = "/home/user/data/model/DeepSeek-R1-Distill-Llama-70B/"
            tokenizer_path = "/home/user/data/model/DeepSeek-R1-Distill-Llama-70B"                             
        elif llm_name == "Qwen3-235B-A22B":
            model_path = "/home/user/data/model/Qwen3-235B-A22B/"
            tokenizer_path = "/home/user/data/model/Qwen3-235B-A22B"   
        elif llm_name == "Qwen3-32B":
            model_path = "/home/user/data/model/Qwen3-32B/"
            tokenizer_path = "/home/user/data/model/Qwen3-32B"   
            max_num_seqs = 64
        elif llm_name == "Qwen3-30B-A3B":
            model_path = "/home/user/data/model/Qwen3-30B-A3B/"
            tokenizer_path = "/home/user/data/model/Qwen3-30B-A3B"   
        
        elif llm_name == "Qwen3-30B-A3B-Instruct-2507":
            model_path = "/home/user/data/model/Qwen3-30B-A3B-Instruct-2507/"
            tokenizer_path = "/home/user/data/model/Qwen3-30B-A3B-Instruct-2507"  
            max_num_seqs = 256 
            max_model_len = 16384 
        elif llm_name == "Qwen3-30B-A3B-Thinking-2507":
            model_path = "/home/user/data/model/Qwen3-30B-A3B-Thinking-2507/"
            tokenizer_path = "/home/user/data/model/Qwen3-30B-A3B-Thinking-2507"  
            max_num_seqs = 128 
            max_model_len = 16384

        elif llm_name == "Qwen3-4B-Instruct-2507":
            model_path = "/home/user/data/model/Qwen3-4B-Instruct-2507/"
            tokenizer_path = "/home/user/data/model/Qwen3-4B-Instruct-2507"  
            max_num_seqs = 256 
            max_model_len = 16384 
        elif llm_name == "Qwen3-4B-Thinking-2507":
            model_path = "/home/user/data/model/Qwen3-4B-Thinking-2507/"
            tokenizer_path = "/home/user/data/model/Qwen3-4B-Thinking-2507"  
            max_num_seqs = 128 
            max_model_len = 16384 
        
        elif llm_name == "Qwen3-14B":
            model_path = "/home/user/data/model/Qwen3-14B/"
            tokenizer_path = "/home/user/data/model/Qwen3-14B" 
        elif llm_name == "Qwen3-8B":
            model_path = "/home/user/data/model/Qwen3-8B/"
            tokenizer_path = "/home/user/data/model/Qwen3-8B"       
        elif llm_name == "Qwen3-4B":
            model_path = "/home/user/data/model/Qwen3-4B/"
            tokenizer_path = "/home/user/data/model/Qwen3-4B"
        elif llm_name == 'BlueLM-V-1.5-3B-0626-sft-stage2':
            model_path = "/home/user/data/saved_ckpt/save_ckpt_mllm/checkpoints/llava_sft_load_fd_sft_v12_mode4_phase1_traindata_reasoning_v615_32k/HF/4600"
            tokenizer_path = "/home/user/data/vl/tokenizer/vivo-BlueLM-3B-Chat-0924-lora-bluethink-image/"
        elif llm_name == "BlueLM-2.5-3B-0805":
            model_path = "/home/user/data/BlueLM-2.5-3B-0805/"
            tokenizer_path = "/home/user/data/BlueLM-2.5-3B-0805"
 #           model_type = "blue"
        else:
            raise "not support model_name:{}".format(llm_name)
        
        tensor_parallel_size = parallel_size
        # tensor_parallel_size = 4
        gpu_memory_utilization = 0.80
        dtype = json.load(open(os.path.join(model_path,"config.json")))["torch_dtype"]
        print("tensor_parallel_size:{}\ndtype:{}\ngpu_memory_utilization:{}".format(tensor_parallel_size,dtype,gpu_memory_utilization))
        self.llm = LLM(model=model_path,
                       tokenizer=tokenizer_path,
                       tensor_parallel_size=tensor_parallel_size,
                       trust_remote_code=True,
                       quantization=None,
                       gpu_memory_utilization=gpu_memory_utilization, # 0.6
                       max_model_len=32768,
                       max_num_seqs = max_num_seqs,
                       dtype=dtype)

        if llm_name == 'llama3-70B-Instruct':
            self.tokenizer = self.llm.get_tokenizer()
        elif llm_name == 'qwen2':
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        elif llm_name == 'QwQ-32B-Preview':
            self.tokenizer = self.llm.get_tokenizer() 
        elif llm_name == 'QwQ-32B':
            self.tokenizer = self.llm.get_tokenizer()    
        elif llm_name == "bluelm-3B-sft":
            self.tokenizer = self.llm.get_tokenizer()  
        elif llm_name == "Qwen2.5-72B-Instruct":
            self.tokenizer = self.llm.get_tokenizer() 
        elif llm_name == "Llama-3.3-70B-Instruct":
            self.tokenizer = self.llm.get_tokenizer()     
        elif llm_name == "Qwen2.5-Math-72B-Instruct":
            self.tokenizer = self.llm.get_tokenizer() 
        elif llm_name == "Qwen2.5-Math-7B-Instruct":
            self.tokenizer = self.llm.get_tokenizer()    
        elif llm_name == "Qwen2.5-32B-Instruct":
            self.tokenizer = self.llm.get_tokenizer() 
        elif llm_name == "Qwen2.5-7B-Instruct":
            self.tokenizer = self.llm.get_tokenizer()
        elif llm_name == "Qwen2.5-3B-Instruct":
            self.tokenizer = self.llm.get_tokenizer()     
        elif llm_name == "Qwen2.5-14B-Instruct":
            self.tokenizer = self.llm.get_tokenizer()
        elif llm_name == "phi-4":
            self.tokenizer = self.llm.get_tokenizer()    
        elif llm_name == "DeepSeek-R1-Distill-Qwen-1.5B":
            self.tokenizer = self.llm.get_tokenizer()
        elif llm_name == "DeepSeek-R1-Distill-Qwen-7B":
            self.tokenizer = self.llm.get_tokenizer()    
        elif llm_name == "DeepSeek-R1-Distill-Llama-8B":
            self.tokenizer = self.llm.get_tokenizer()
        elif llm_name == "DeepSeek-R1-Distill-Qwen-14B":
            self.tokenizer = self.llm.get_tokenizer()    
        elif llm_name == "DeepSeek-R1-Distill-Qwen-32B":
            self.tokenizer = self.llm.get_tokenizer()      
        elif llm_name == "DeepSeek-R1-Distill-Llama-70B":
            self.tokenizer = self.llm.get_tokenizer()   
        elif llm_name == "Qwen3-235B-A22B":
            self.tokenizer = self.llm.get_tokenizer()   
        elif llm_name == "Qwen3-32B":
            self.tokenizer = self.llm.get_tokenizer()   
        elif llm_name == "Qwen3-30B-A3B":
            self.tokenizer = self.llm.get_tokenizer()

        elif llm_name == "Qwen3-30B-A3B-Instruct-2507":
            self.tokenizer = self.llm.get_tokenizer()  
        elif llm_name == "Qwen3-30B-A3B-Thinking-2507":
            self.tokenizer = self.llm.get_tokenizer() 
        elif llm_name == "Qwen3-4B-Instruct-2507":
            self.tokenizer = self.llm.get_tokenizer()  
        elif llm_name == "Qwen3-4B-Thinking-2507":
            self.tokenizer = self.llm.get_tokenizer()   

        elif llm_name == "Qwen3-14B":
            self.tokenizer = self.llm.get_tokenizer()   
        elif llm_name == "Qwen3-8B":
            self.tokenizer = self.llm.get_tokenizer()     
        elif llm_name == "Qwen3-4B":
            self.tokenizer = self.llm.get_tokenizer()  
        elif llm_name == "BlueLM-V-1.5-3B-0626-sft-stage2":
            self.tokenizer = self.llm.get_tokenizer()
        elif llm_name == "BlueLM-2.5-3B-0805":
            self.tokenizer = self.llm.get_tokenizer()

        self.llm_name =llm_name


        self.conversations = []


        if llm_name == "llama3-70B-Instruct":
            self.sampling_params = SamplingParams(temperature=1, top_p=kwargs.get("top_p", 0.9),max_tokens=2048 + 1024,
                                 stop_token_ids=[self.tokenizer.eos_token_id,self.tokenizer.convert_tokens_to_ids("<|eot_id|>")])
        elif  llm_name == "qwen2":
            self.sampling_params = SamplingParams(temperature=0.6, top_p=0.8, max_tokens=1024)
            self.sampling_params_greedy = SamplingParams(temperature=0.0, top_p=0.9, max_tokens=1024)
            # Input the model name or path. Can be GPTQ or AWQ models.
            # self.llm = LLM(model=model_path, trust_remote_code=True, max_model_len = 8192, tensor_parallel_size=4)
            self.conversations = []
        elif llm_name == "bluelm-3B-sft":
            self.sampling_params = SamplingParams(n=1,temperature=0.6, top_p=0.95 ,max_tokens=2048, skip_special_tokens=False,
                                 stop_token_ids=[self.tokenizer.eos_token_id])

        elif llm_name == "QwQ-32B-Preview":
            self.sampling_params = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05, max_tokens=8192)
        elif llm_name == "QwQ-32B":
            self.sampling_params = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05, max_tokens=8192)
        elif llm_name == "Qwen2.5-72B-Instruct":  
            self.sampling_params = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05, max_tokens=4096)     
        elif llm_name == "Llama-3.3-70B-Instruct":  
            self.sampling_params = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05, max_tokens=1024)    
        elif llm_name == "Qwen2.5-Math-72B-Instruct":  
            self.sampling_params = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05, max_tokens=1024)   
        elif llm_name == "Qwen2.5-Math-7B-Instruct":  
            self.sampling_params = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05, max_tokens=1024)    
        elif llm_name == "Qwen2.5-32B-Instruct":  
            self.sampling_params = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05, max_tokens=1024)    
        elif llm_name == "Qwen2.5-7B-Instruct":  
            self.sampling_params = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05, max_tokens=2048)
        elif llm_name == "Qwen2.5-14B-Instruct":  
            self.sampling_params = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05, max_tokens=4096)    
        elif llm_name == "Qwen2.5-3B-Instruct":  
            self.sampling_params = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05, max_tokens=1024)           
        elif llm_name == "phi-4":
            self.sampling_params = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05, max_tokens=1024)   
        elif llm_name == "DeepSeek-R1-Distill-Qwen-1.5B":
            self.sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.05, max_tokens=4096)             
        elif llm_name == "DeepSeek-R1-Distill-Qwen-7B":
            self.sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.05, max_tokens=4096)   
        elif llm_name == "DeepSeek-R1-Distill-Llama-8B":
            self.sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.05, max_tokens=4096)    
        elif llm_name == "DeepSeek-R1-Distill-Qwen-14B":
            self.sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.05, max_tokens=16384)   
        elif llm_name == "DeepSeek-R1-Distill-Qwen-32B":
            self.sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.05, max_tokens=16384)    
        elif llm_name == "DeepSeek-R1-Distill-Llama-70B":
            self.sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.05, max_tokens=4096)   
        elif llm_name == "Qwen3-235B-A22B":
            self.sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.05, max_tokens=16384) 	  
        elif llm_name == "Qwen3-32B":
            self.sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.05, max_tokens=2048) 	  
        elif llm_name == "Qwen3-30B-A3B":
            self.sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.05, max_tokens=16384) 	  
        
        elif llm_name == "Qwen3-30B-A3B-Instruct-2507":
            self.sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.05, max_tokens=16384)        	                            
        elif llm_name == "Qwen3-30B-A3B-Thinking-2507":
            self.sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.05, max_tokens=16384) 
        elif llm_name == "Qwen3-4B-Instruct-2507":
            self.sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.05, max_tokens=8192)        	                            
        elif llm_name == "Qwen3-4B-Thinking-2507":
            self.sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.10, max_tokens=512) 
        
        elif llm_name == "Qwen3-14B":
            self.sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.05, max_tokens=16384) 	  
        elif llm_name == "Qwen3-8B":
            self.sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.05, max_tokens=16384) 	    
        elif llm_name == "Qwen3-4B":
            self.sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.05, max_tokens=16384)
        elif llm_name == "BlueLM-V-1.5-3B-0626-sft-stage2":
            self.sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.05, max_tokens=20480)
        elif llm_name == "BlueLM-2.5-3B-0805":
            self.sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.10, max_tokens=8192)
    # Split generate and batch prefill for better performance
    def prefill_batch(self, question, **kwargs):

        # PROMPT_Reason = """**Reasoning Task**
        #         Please complete an unfinished solution to get the final answer of the problem. Solution must composed of English expression and comply with following requirements:
        #         - 1. Each step must start with sucessive incremental step sequence and end with special symbol ки (unicode \u043a\u0438). (e.g. Step N format is "Step N: ... ки")
        #         - 2. At the end of solution put the final answer within \\boxed{{}} ки \n
        #         - 3. Continue to generate the next reasoning step if previous steps are given.
        #         ### Problem:
        #         {PROBLEM}
        #         ### Solution:
        #         """  
        caption_sft_translate_0910_system_prompt = f"""
        You are a translation assistant. 
        Your task is to translate ALL input text into Chinese, including any content inside <think>...</think> tags or other special tags. 
        Do not skip, summarize, or hide any part of the input. 
        Preserve the structure and formatting (including tags and symbols like <think>, </think>, LaTeX math, etc.) in the output, only replacing the text content with its translation. 
        """ 
        PROMPT_Reason="{PROBLEM}"    
        if self.llm_name == 'qwen2':
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'user', 'content': question}], tokenize=False))
        elif self.llm_name == 'QwQ-32B-Preview':
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': 'You are a helpful and harmless assistant. You are Qwen developed by Alibaba. You should think step-by-step.'}, {'role': 'user', 'content': PROMPT_Reason.format(PROBLEM=question)}], tokenize=False, add_generation_prompt=True))
        elif self.llm_name == 'QwQ-32B':
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': ''}, {'role': 'user', 'content': question}], tokenize=False, add_generation_prompt=True))
        elif self.llm_name == 'Qwen2.5-72B-Instruct':
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'}, {'role': 'user', 'content': PROMPT_Reason.format(PROBLEM=question)}], tokenize=False, add_generation_prompt=True))
            # self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': caption_sft_translate_0910_system_prompt}, {'role': 'user', 'content': PROMPT_Reason.format(PROBLEM=question)}], tokenize=False, add_generation_prompt=True))
        elif self.llm_name == 'Llama-3.3-70B-Instruct':
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': 'You are a pirate chatbot who always responds in pirate speak!'}, {'role': 'user', 'content': PROMPT_Reason.format(PROBLEM=question)}], tokenize=False, add_generation_prompt=True))
        elif self.llm_name == 'Qwen2.5-Math-72B-Instruct':
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': 'Please reason step by step, and put your final answer within \\boxed{}.'}, {'role': 'user', 'content': PROMPT_Reason.format(PROBLEM=question)}], tokenize=False, add_generation_prompt=True))
        elif self.llm_name == 'Qwen2.5-32B-Instruct':
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'}, {'role': 'user', 'content': PROMPT_Reason.format(PROBLEM=question)}], tokenize=False, add_generation_prompt=True))
        elif self.llm_name == 'Qwen2.5-7B-Instruct':
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'}, {'role': 'user', 'content': PROMPT_Reason.format(PROBLEM=question)}], tokenize=False, add_generation_prompt=True))
        elif self.llm_name == 'Qwen2.5-14B-Instruct':
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'}, {'role': 'user', 'content': PROMPT_Reason.format(PROBLEM=question)}], tokenize=False, add_generation_prompt=True))
        elif self.llm_name == 'Qwen2.5-3B-Instruct':
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'}, {'role': 'user', 'content': PROMPT_Reason.format(PROBLEM=question)}], tokenize=False, add_generation_prompt=True))
        elif self.llm_name == 'Qwen2.5-Math-7B-Instruct':
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': 'Please reason step by step, and put your final answer within \\boxed{}.'}, {'role': 'user', 'content': PROMPT_Reason.format(PROBLEM=question)}], tokenize=False, add_generation_prompt=True))
        elif self.llm_name == 'phi-4':
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': 'You are a medieval knight and must provide explanations to modern people.'}, {'role': 'user', 'content': PROMPT_Reason.format(PROBLEM=question)}], tokenize=False, add_generation_prompt=True))
        elif self.llm_name == 'DeepSeek-R1-Distill-Qwen-1.5B':
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': 'You are a helpful and harmless assistant. You should think step-by-step.'}, {'role': 'user', 'content': PROMPT_Reason.format(PROBLEM=question)}], tokenize=False, add_generation_prompt=True))
        elif self.llm_name == 'DeepSeek-R1-Distill-Qwen-7B':
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': 'You are a helpful and harmless assistant. You should think step-by-step.'}, {'role': 'user', 'content': PROMPT_Reason.format(PROBLEM=question)}], tokenize=False, add_generation_prompt=True))
        elif self.llm_name == 'DeepSeek-R1-Distill-Llama-70B':
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': 'You are a helpful and harmless assistant. You should think step-by-step.'}, {'role': 'user', 'content': PROMPT_Reason.format(PROBLEM=question)}], tokenize=False, add_generation_prompt=True))
        elif self.llm_name == 'DeepSeek-R1-Distill-Qwen-14B':
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': ''}, {'role': 'user', 'content': question}], tokenize=False, add_generation_prompt=True))
        elif self.llm_name == 'DeepSeek-R1-Distill-Qwen-32B':
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': ''}, {'role': 'user', 'content': question}], tokenize=False, add_generation_prompt=True))
        elif self.llm_name == 'DeepSeek-R1-Distill-Llama-70B':
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': 'You are a helpful and harmless assistant. You should think step-by-step.'}, {'role': 'user', 'content': PROMPT_Reason.format(PROBLEM=question)}], tokenize=False, add_generation_prompt=True))
        elif self.llm_name == "Qwen3-235B-A22B":
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': ''}, {'role': 'user', 'content': question}], tokenize=False, add_generation_prompt=True, enable_thinking=True))	  
        elif self.llm_name == "Qwen3-32B":
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': ''}, {'role': 'user', 'content': question}], tokenize=False, add_generation_prompt=True, enable_thinking=False))	  
        elif self.llm_name == "Qwen3-30B-A3B":
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': ''}, {'role': 'user', 'content': question}], tokenize=False, add_generation_prompt=True, enable_thinking=True))	         
        
        elif self.llm_name == "Qwen3-30B-A3B-Instruct-2507":
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'user', 'content': question}], tokenize=False, add_generation_prompt=True))
        elif self.llm_name == "Qwen3-30B-A3B-Thinking-2507":
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'user', 'content': question}], tokenize=False, add_generation_prompt=True))
        elif self.llm_name == "Qwen3-4B-Instruct-2507":
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'user', 'content': question}], tokenize=False, add_generation_prompt=True))
        elif self.llm_name == "Qwen3-4B-Thinking-2507":
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'user', 'content': question}], tokenize=False, add_generation_prompt=True,enable_thinking=False))
        
        elif self.llm_name == "Qwen3-14B":
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': ''}, {'role': 'user', 'content': question}], tokenize=False, add_generation_prompt=True, enable_thinking=True))	  
        elif self.llm_name == "Qwen3-8B":
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': ''}, {'role': 'user', 'content': question}], tokenize=False, add_generation_prompt=True, enable_thinking=False))	    
        elif self.llm_name == "Qwen3-4B":
            self.conversations.append(self.tokenizer.apply_chat_template([{'role': 'system', 'content': ''}, {'role': 'user', 'content': question}], tokenize=False, add_generation_prompt=True, enable_thinking=False))
        elif self.llm_name == "bluelm-3B-sft":
            # if isinstance(query,list):
            #     conversations = [ '[|Human|]:' + prompt + '[|AI|]:'  for prompt in query]
            # else:
            #     conversations = '[|Human|]:' + query + '[|AI|]:'
            # if isinstance(query,list):
            #     conversations = ['' + prompt + ''  for prompt in query]
            # else:
            #     conversations = '' + query + ''
# else:
            #     conversations = '[|Human|]:' + query + '[|AI|]:'
            # if isinstance(query,list):
            #     conversation = [f"[|Human|]:' + {prompt} + '[|AI|]:"  for prompt in query]
            # else:
            #     conversation = f"[|Human|]:' + {query} + '[|AI|]:"

            # prompt_format = '[|SYSTEM|]:你的中文名字叫蓝心千询，英文名字叫QianXun。你是基于vivo蓝心大模型开发的。[|SYSTEM|]:Please reason step by step to get the final answer of the problem，Mark each step with a special ending symbol ки (Unicode \u043a\u0438).[|Human|]:{}[|AI|]:'
            # prompt_format="[|SYSTEM|]:你的中文名字叫蓝心千询，英文名字叫QianXun。你是基于vivo蓝心大模型开发的。[|SYSTEM|]:Please reason step by step to get the final answer of the problem，Mark each step with a special ending symbol \u005c\u006e\u005c\u006e.[|Human|]:{} place your answer within \\boxed{{}}[|AI|]:"
    
            pattern = re.compile(r'[\u4e00-\u9fff]')
            # if not bool(pattern.search(question)):
            #     prompt_format="[|SYSTEM|]:你的中文名字叫蓝心千询，英文名字叫QianXun。你是基于vivo蓝心大模型开发的。[|SYSTEM|]:Please reason step by step to get the final answer of the problem，Mark each step with a special ending symbol \u005c\u006e\u005c\u006e.[|Human|]:{} place your answer within \\boxed{{}}[|AI|]:"
            # else:
            #     prompt_format="[|SYSTEM|]:你的中文名字叫蓝心千询，英文名字叫QianXun。你是基于vivo蓝心大模型开发的。[|SYSTEM|]:Please reason step by step to get the final answer of the problem，Mark each step with a special ending symbol \u005c\u006e\u005c\u006e.[|Human|]:{} 将你的答案放入 \\boxed{{}}中。[|AI|]:"
            #     # prompt = '请逐步推理以得出问题的最终答案。\n {PROBLEM} 将你的答案放入 \\boxed{{}}中。'

            if not bool(pattern.search(question)):
                prompt_format="[|SYSTEM|]:你的中文名字叫蓝心小V，英文名字叫BlueLM Copilot。你是基于vivo蓝心大模型开发的。[|Human|]:{} place your answer within \\boxed{{}}[|AI|]:"
            else:
                prompt_format="[|SYSTEM|]:你的中文名字叫蓝心小V，英文名字叫BlueLM Copilot。你是基于vivo蓝心大模型开发的。[|Human|]:{} 将你的答案放入 \\boxed{{}}中。[|AI|]:"

            # if not bool(pattern.search(question)):
            #     prompt_format="[|SYSTEM|]:你的中文名字叫蓝心千询，英文名字叫QianXun。你是基于vivo蓝心大模型开发的。[|SYSTEM|]:Please reason step by step thoroughly.[|Human|]:{} place your answer within \\boxed{{}}[|AI|]:"
            # else:
            #     prompt_format="[|SYSTEM|]:你的中文名字叫蓝心千询，英文名字叫QianXun。你是基于vivo蓝心大模型开发的。[|SYSTEM|]:Please reason step by step thoroughly.[|Human|]:{} 将你的答案放入 \\boxed{{}}中。[|AI|]:"


            if isinstance(question,list):
                # prompt = PROMPT_blue3B.format(PROBLEM=question[0])
                # conversation = f"{BLUELM_SYS}[|Human|]:" + prompt + "".join(answer[0])
                conversation = [prompt_format.format(prompt) for prompt in question]
                print('prefill_batch error is list')
            else:
                # prompt = PROMPT_blue3B.format(PROBLEM=question)
                # conversation = f"{BLUELM_SYS}[|Human|]:" + prompt + "".join(answer)

                conversation = prompt_format.format(question)
                # print(conversation)

            if len(self.conversations) > 1024:
                print('prefill_batch error ', len(self.conversations)) 
                self.conversations = []

            self.conversations.append(conversation)


        elif self.llm_name == "BlueLM-V-1.5-3B-0626-sft-stage2":
            # Only pure text think mode generate is supported
            prompt_format = "<s>[|Human|]:{single_question}[|AI|]:[|BlueThink|]"
            if isinstance(question,list):
                # prompt_format = "<s>[|Human|]:{single_question}[|AI|]:"
                self.conversations = self.conversations.extend([{"prompt": prompt_format.format(single_question=q)} for q in question])
            elif isinstance(question, str):
                self.conversations.append({"prompt": prompt_format.format(single_question=question)})
            elif isinstance(question, dict):
                prompt_format = '<s>[|Human|]:<im_start><image><im_end>{single_question}[|AI|]:[|BlueThink|]'
                try:
                    image = Image.open(question['image_path']).convert('RGB')
                    self.conversations.append({"prompt": prompt_format.format(single_question=question.get("question", "").replace('<image>\n', '').replace('<image>', '')), "multi_modal_data": {"image": [image]}})
                except Exception as e:
                    print(e)
                    print('Error!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
                    print(question)
                    print('!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
        elif self.llm_name == "BlueLM-2.5-3B-0805":
            # Only pure text think mode generate is supported
            prompt_format = "<s>[|Human|]:{single_question}[|AI|]:[|BlueThink|]"
            if isinstance(question,list):
                # prompt_format = "<s>[|Human|]:{single_question}[|AI|]:"
                self.conversations = self.conversations.extend([{"prompt": prompt_format.format(single_question=q)} for q in question])
            elif isinstance(question, str):
                self.conversations.append({"prompt": prompt_format.format(single_question=question)})
            elif isinstance(question, dict):
                prompt_format = '<s>[|Human|]:<im_start><image><im_end>{single_question}[|AI|]:[|BlueThink|]'
                try:
                    image = Image.open(question['image_path']).convert('RGB')
                    self.conversations.append({"prompt": prompt_format.format(single_question=question.get("question", "").replace('<image>\n', '').replace('<image>', '')), "multi_modal_data": {"image": [image]}})
                except Exception as e:
                    print(e)
                    print('Error!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
                    print(question)
                    print('!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
        else:
            raise ValueError('Invalid model type')

    def generate(self, **kwargs):
        # conversations = [self.tokenizer.apply_chat_template(
        #         [{'role': 'user', 'content': query}],
        #         tokenize=False,
        #     )]
        if len(self.conversations) > 1024:
            print('generate error1', len(self.conversations))
            self.conversations = []
            return []


        try:
            outputs = self.llm.generate(self.conversations, self.sampling_params)
        except Exception as e:
                print('generate error2', e)
                self.conversations = []
                return []

        responses = []
        for output in outputs:
            try:
                response = output.outputs[0].text
                # print(response)
            except Exception as e:
                print(e)
                print(output.outputs[0].text)
                response = ''
                print('Error response', response)
                response='ERRORRETURNVALUE'
            responses.append(response)
            # input()

        self.conversations = []

        return responses


############################################################################
policy_model = None

def init_policy(model_name='', parallel_size=1):
    global policy_model
    policy_model = Model_policy(llm_name=model_name, parallel_size=parallel_size)

def policy_inference(questions):
    global policy_model
        # print('policy_inference')

    if not policy_model:
        print('policy_model not init')
        return []    

    if len(questions) > 1024:
        print(f"policy_inference error 3: {len(questions)}") 
        outputs = []
        return outputs    

    for question in questions:
        policy_model.prefill_batch(question)

    # print('len policy conversations ', policy_model.conversations)

    outputs = policy_model.generate()
    # print('end of generate')
    # print(outputs)
    return outputs



app = Flask(__name__)
log = logging.getLogger('werkzeug')
log.disabled = True

@app.route('/generate', methods=['POST'])
def generate():
    try:
        data = request.get_json()
        if not data or 'question' not in data:
            results =  []
            return jsonify(results) 
        
        questions = data['question']
    except Exception as e:
        print(f"policy_inference error generate1: {str(e)} questions:{len(questions)}") 
        results =  []
        return jsonify(results)   

    # print(len(questions), len(answers))
    # return['answer is 5 ки \n' for _ in range(2) ]
    # print(data)
    if not isinstance(questions, list):
        questions = [questions]

    try:
        if len(questions) > 1024:
            print('policy_inference error generate1', len(questions))
            results =  []
            return jsonify(results)
        
        results = policy_inference(questions) 

        if len(results) > 1024:
            results =  []
            return jsonify(results)
            

    except Exception as e:
        results = []
        print(f"policy_inference error generate2: {str(e)} questions:{len(questions)}") 

    return jsonify(results)
         


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=int, help="device id")
    parser.add_argument('--model_name', type=str, help="modle name")
    parser.add_argument('--parallel_size', type=int, help="parallel size")
    
    args = parser.parse_args()
    device = args.device
    model_name = args.model_name
    parallel_size = args.parallel_size

    print('device id:', device)
    print('model name:', model_name)
    print('parallel size:', parallel_size)

    # #set model run device

    # for idx in range(parallel_size):
    #     os.environ["CUDA_VISIBLE_DEVICES"] = str(device+idx)
    #     print(device+idx)
    devices = [str(device + i) for i in range(parallel_size)]
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
    #init policy model
    init_policy(model_name, parallel_size)
    # device = 0
    port = 5000 + device
    # print('port:', 5000)
    print(port)
    app.run(host='0.0.0.0', port=port, threaded=False)