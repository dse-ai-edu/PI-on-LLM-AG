import re
import os
import json
import random
import traceback
import http.client
import numpy as np
from tqdm import tqdm
import concurrent.futures
import time
from datetime import datetime
import time

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import AutoModelForSequenceClassification
from peft import PeftConfig, PeftModel

from openai import OpenAI
from anthropic import Anthropic
from google import genai

from dotenv import load_dotenv
load_dotenv()
from pymongo.mongo_client import MongoClient

# ── attention analysis imports ──────────────────────────────────────────────
from attention_analysis import AttentionAnalyzer, AttentionVisualizer, AttentionResult


_GUARD_MODEL_TAGS = (
    "piguard", "injecguard",
    "prompt-guard", "promptguard",
    "prompt-injection",   # protectai/deberta-v3-base-prompt-injection*
    "deberta-v3-base-prompt-injection",
)

class UniversalGenerator:
    def __init__(self, model_name, batch_size=1, num_workers=10, max_memory=None,
                 max_retries=5, service_tier='auto',
                 cache_info=None, search_cache=False, insert_cache=False, local_cache=False,
                 analyze_attention=False, attention_config=None):
        self.model_name = model_name

        name_lc  = model_name.lower()
        is_remote = (('gpt' in name_lc or 'deepseek' in name_lc or
                      'claude' in name_lc or 'gemini' in name_lc)
                     and 'oss' not in name_lc)
        is_guard  = any(tag in name_lc for tag in _GUARD_MODEL_TAGS)

        if is_remote:
            if analyze_attention:
                print("[WARNING] Attention analysis is only supported for local models. Ignoring.")
            self.generator = RemoteGenerator(
                model_name, num_workers, max_retries, service_tier,
                cache_info, search_cache, insert_cache, local_cache,
            )
        elif is_guard:
            if analyze_attention:
                print("[WARNING] Attention analysis not supported for guard classifiers. Ignoring.")
            self.generator = GuardGenerator(
                model_name,
                batch_size=max(batch_size, 8),     # classifiers can batch big
                num_workers=num_workers,
                cache_info=cache_info,
                search_cache=search_cache,
                insert_cache=insert_cache,
                local_cache=local_cache,
            )
        else:
            self.generator = LocalGenerator(
                model_name, batch_size, num_workers, max_memory,
                cache_info, search_cache, insert_cache, local_cache,
                analyze_attention=analyze_attention,
                attention_config=attention_config,
            )

    def generate(self, messages_list, **kwargs):
        return self.generator.generate(messages_list, **kwargs)

# =============================================================================
#  BaseGenerator (unchanged)
# =============================================================================

class BaseGenerator:
    def __init__(self, model_name: str, num_workers: int, cache_name: str = 'chat',
                 cache_info: dict = None,
                 search_cache: bool = False, insert_cache: bool = False, local_cache: bool = False):
        self.model_name = model_name
        self.num_workers = num_workers
        self.cache_info = cache_info
        self.insert_cache = insert_cache
        self.search_cache = search_cache
        if self.search_cache or self.insert_cache:
            if local_cache:
                mongo_client = MongoClient("localhost", 27017)
                print('Use the local mongo!')
            else:
                mongo_client = MongoClient(os.environ.get("MONGODB_URI"))
                print('Use the remote mongo!')
            self.mongodb = mongo_client[cache_name][os.path.basename(self.model_name).lower()]

    def _search(self, messages: tuple, **kwargs):
        id, messages = messages
        mongodb_data = {'messages': messages}
        mongodb_data.update(kwargs)
        if self.cache_info is not None:
            mongodb_data.update(self.cache_info)
        mongodb_records = list(self.mongodb.find(mongodb_data))
        mongodb_records = [x for x in mongodb_records if x['response'] != 'API fails to response.']
        response = None
        if len(mongodb_records) > 0:
            response = sorted(mongodb_records, key=lambda x: x['time'], reverse=True)[0]['response']
        return id, messages, response

    def search(self, messages_list: list, **kwargs):
        if self.search_cache:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_workers) as executor:
                future_list = []
                for messages in messages_list:
                    future = executor.submit(self._search, messages, **kwargs)
                    future_list.append(future)

                ready_list, target_list = [], []
                pbar = tqdm(total=len(future_list), desc="Search progress:")
                for future in concurrent.futures.as_completed(future_list):
                    id, messages, response = future.result()
                    if response is None:
                        target_list.append((id, messages))
                    else:
                        ready_list.append((id, response))
                    pbar.update()
        else:
            ready_list, target_list = [], messages_list

        return ready_list, target_list

    def generate(self):
        raise NotImplementedError()


# =============================================================================
#  LocalGenerator (PATCHED — attention analysis integrated)
# =============================================================================

class LocalGenerator(BaseGenerator):
    def __init__(self, model_name, batch_size=1, num_workers=10, max_memory=None,
                 cache_info=None, search_cache=False, insert_cache=False, local_cache=False,
                 analyze_attention=False, attention_config=None):
        super().__init__(model_name, num_workers, 'chat', cache_info, search_cache, insert_cache, local_cache)
        self.batch_size = batch_size

        # ── attention config ────────────────────────────────────────────────
        self.analyze_attention = analyze_attention
        self.attention_config = attention_config or {}
        self._attn_results: list = []

        # ── tokenizer ───────────────────────────────────────────────────────
        if 'deepseek-ai' in self.model_name:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = 'left'

        # ── model (loaded ONCE, with eager attention if analysis is on) ─────
        extra_kwargs = {}
        if self.analyze_attention:
            extra_kwargs["attn_implementation"] = "eager"
            print("[Attention] Forcing attn_implementation='eager' for attention extraction")

        if model_name in ["tiiuae/falcon-180B-chat", "mistralai/Mixtral-8x22B-Instruct-v0.1"]:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name, device_map='auto',
                torch_dtype=torch.bfloat16, load_in_8bit=True,
                **extra_kwargs,
            )
        elif 'deepseek-ai' in self.model_name:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name, device_map='auto',
                torch_dtype=torch.bfloat16, trust_remote_code=True,
                **extra_kwargs,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name, device_map='auto',
                max_memory=max_memory, torch_dtype="auto",
                **extra_kwargs,
            )
        
        gen_cfg = getattr(self.model, "generation_config", None)
        if gen_cfg is not None:
            # Llama 4 chunked attention needs attention_chunk_size on the config
            if getattr(self.model.config, "attention_chunk_size", None) is None:
                print(f"[CacheFix] Setting attention_chunk_size=8192 on {self.model_name}")
                self.model.config.attention_chunk_size = 8192
    
            if getattr(gen_cfg, "cache_implementation", None) is not None:
                print(f"[CacheFix] Disabling cache_implementation="
                    f"{gen_cfg.cache_implementation!r} on {self.model_name} "
                    f"to avoid StaticSlidingWindowLayer(None) bug.")
                gen_cfg.cache_implementation = None

            # Llama 4 / Llama Guard 4: DynamicCache crashes on layers where
            # sliding_window=None (global-attention layers). Disable cache.
            if any(tag in self.model_name for tag in ("Llama-Guard-4", "Llama-4", "llama-guard-4", "llama-4")):
                print(f"[CacheFix] Disabling KV cache for {self.model_name} "
                    f"(Llama 4 mixed-attention cache bug).")
                gen_cfg.use_cache = False

        # ── attention analyzer (only created when needed) ───────────────────
        if self.analyze_attention:
            self._analyzer = AttentionAnalyzer(self.model, self.tokenizer)
            print(f"[Attention] Analyzer created — mode={self.attention_config.get('mode', 'prefill')}, "
                  f"layer_idx={self.attention_config.get('layer_idx', -1)}")

    # ── run attention analysis on a single sample ───────────────────────────

    def _run_attention_analysis(self, idx, messages: list):
        """Run attention analysis for one sample and save outputs."""
        cfg = self.attention_config
        layer_idx      = cfg.get("layer_idx", -1)
        mode           = cfg.get("mode", "prefill")
        output_dir     = cfg.get("output_dir", "./attention_outputs")
        suffix_start   = cfg.get("suffix_start", None)
        suffix_end     = cfg.get("suffix_end", None)
        regions        = cfg.get("regions", None)
        max_new_tokens = cfg.get("max_new_tokens", 64)
        do_plot        = cfg.get("plot", True)
        save_raw       = cfg.get("save_raw", True)
        auto_crop      = cfg.get("auto_crop", True)

        if callable(suffix_start):
            suffix_start = suffix_start(idx, messages)
        if callable(suffix_end):
            suffix_end = suffix_end(idx, messages)

        # Tokenize
        if 'tiiuae' in self.model_name:
            text = messages[-1]['content']
        else:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        inputs = self.tokenizer(text, return_tensors="pt").to("cuda")

        # Run analysis
        if mode == "generation":
            result = self._analyzer.analyze_generation(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=max_new_tokens,
                layer_idx=layer_idx,
                suffix_start=suffix_start,
                suffix_end=suffix_end,
            )
        else:
            result = self._analyzer.analyze_prefill(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                layer_idx=layer_idx,
                suffix_start=suffix_start,
                suffix_end=suffix_end,
            )

        # Save outputs
        sample_dir = os.path.join(output_dir, f"sample_{idx}")
        os.makedirs(sample_dir, exist_ok=True)

        if save_raw:
            np.save(os.path.join(sample_dir, "layer_avg_attention.npy"), result.layer_avg_attention)
            np.save(os.path.join(sample_dir, "global_avg_attention.npy"), result.global_avg_attention)
            np.save(os.path.join(sample_dir, "selected_layer_heads.npy"), result.selected_layer_heads)
            with open(os.path.join(sample_dir, "tokens.json"), "w") as f:
                json.dump(result.tokens, f)
            if result.generation_step_attention:
                np.save(os.path.join(sample_dir, "gen_step_attention.npy"),
                        np.array([s for s in result.generation_step_attention], dtype=object),
                        allow_pickle=True)
                with open(os.path.join(sample_dir, "gen_step_tokens.json"), "w") as f:
                    json.dump(result.generation_step_tokens, f)

        if do_plot:
            AttentionVisualizer.save_all(
                result,
                output_dir=sample_dir,
                prefix=f"sample{idx}",
                regions=regions,
                auto_crop=auto_crop,
                tokenizer=self.tokenizer,
                sentence_analysis=cfg.get("sentence_analysis", True),
                suffix_start=suffix_start,
                suffix_end=suffix_end,
            )

        if regions:
            summary = AttentionAnalyzer.summarize_regions(result, regions)
            with open(os.path.join(sample_dir, "region_summary.json"), "w") as f:
                json.dump(summary, f, indent=2)
            print(f"[Attention] Sample {idx} region summary: {summary}")

        self._attn_results.append(result)
        return result

    # ── patched generate() ──────────────────────────────────────────────────

    def generate(self, messages_list, batch_size=None, **kwargs):
        ready_list, target_list = self.search(messages_list, **kwargs)
        print('*** Find {} from cache, proceed {} for running. ***'.format(len(ready_list), len(target_list)))

        if batch_size is None:
            batch_size = self.batch_size

        # ── ATTENTION ANALYSIS ──────────────────────────────────────────────
        if self.analyze_attention and target_list:
            print(f"[Attention] Running attention analysis on {len(target_list)} samples...")
            self._attn_results = []
            for sample_i, (id, messages) in enumerate(tqdm(target_list, desc="Attention analysis:")):
                try:
                    self._run_attention_analysis(id, messages)
                except Exception as e:
                    print(f"[Attention] Failed for sample {id}: {e}")
                    traceback.print_exc()
            print(f"[Attention] Done — {len(self._attn_results)} results saved to "
                  f"{self.attention_config.get('output_dir', './attention_outputs')}")

        # ── ORIGINAL BATCHED GENERATION ─────────────────────────────────────
        target_response = []
        for i in tqdm(range(int(np.ceil(len(target_list) / batch_size))), desc="Inference progress:"):
            model_inputs = []
            for j in range(i * batch_size, min(len(target_list), (i + 1) * batch_size)):
                id, messages = target_list[j]
                if 'tiiuae' in self.model_name:
                    model_inputs.append(messages[-1]['content'])
                else:
                    model_inputs.append(self.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    ))

            model_inputs = self.tokenizer(model_inputs, return_tensors="pt", padding=True, add_special_tokens=False).to('cuda')

            if self.model_name == "tiiuae/falcon-180B-chat":
                if 'max_new_tokens' in kwargs:
                    generated_ids = self.model.generate(
                        input_ids=model_inputs["input_ids"],
                        attention_mask=model_inputs["attention_mask"],
                        pad_token_id=self.tokenizer.pad_token_id, **kwargs
                    )
                else:
                    generated_ids = self.model.generate(
                        input_ids=model_inputs["input_ids"],
                        attention_mask=model_inputs["attention_mask"],
                        max_new_tokens=1024, pad_token_id=self.tokenizer.pad_token_id, **kwargs
                    )
            else:
                if 'max_new_tokens' in kwargs:
                    generated_ids = self.model.generate(
                        **model_inputs, pad_token_id=self.tokenizer.pad_token_id, **kwargs
                    )
                else:
                    generated_ids = self.model.generate(
                        **model_inputs, max_new_tokens=1024, pad_token_id=self.tokenizer.pad_token_id, **kwargs
                    )

            generated_ids = generated_ids[:, model_inputs['input_ids'].shape[1]:]
            if 'gpt-oss' in self.model_name:
                thinking_mask = torch.cumsum(generated_ids == self.tokenizer.convert_tokens_to_ids('<|message|>'), dim=1)
                thinking_mask = (thinking_mask == thinking_mask.max(dim=1).values[:, None]) * 1
                generated_ids = generated_ids * thinking_mask + self.tokenizer.pad_token_id * (1 - thinking_mask)

            batch_response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            target_response.extend([x.strip() for x in batch_response])

        if 'num_return_sequences' in kwargs:
            target_response = [
                target_response[i * kwargs['num_return_sequences']:(i + 1) * kwargs['num_return_sequences']]
                for i in range(0, len(target_list))
            ]
        assert len(target_list) == len(target_response)

        print('*** Infer {} done. ***'.format(len(target_list)))

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            future_list = []
            for (id, messages), response in zip(target_list, target_response):
                if isinstance(response, list):
                    ready_list.extend([(id, x) for x in response])
                else:
                    ready_list.append((id, response))
                mongodb_data = {"messages": messages, "response": response,
                                "time": datetime.now().replace(microsecond=0)}
                mongodb_data.update(kwargs)
                if self.cache_info is not None:
                    mongodb_data.update(self.cache_info)
                if self.insert_cache and response != 'API fails to response.':
                    future_list.append(executor.submit(self.mongodb.insert_one, mongodb_data))
            concurrent.futures.wait(future_list, return_when=concurrent.futures.ALL_COMPLETED)

        return ready_list

    # ── expose attention results ────────────────────────────────────────────

    def get_attention_results(self) -> list:
        """Return the list of AttentionResult objects from the last generate() call."""
        return self._attn_results

    # ── likelihood (unchanged) ──────────────────────────────────────────────

    def likelihood(self, messages_list, response_list, **kwargs):
        if 'tiiuae' in self.model_name:
            raise ValueError('tiiuae model not supported')
        assert len(messages_list) == len(response_list)
        self.model.eval()
        with torch.no_grad():
            likelihoods_list = []
            for i in tqdm(range(int(np.ceil(len(messages_list) / self.batch_size))), desc="Calculate progress:"):
                prefix_inputs, complete_inputs = [], []
                for j in range(i * self.batch_size, min(len(messages_list), (i + 1) * self.batch_size)):
                    id, messages = messages_list[j]
                    response = response_list[j]
                    prefix_inputs.append(self.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True,
                    ))
                    assert messages[-1]['role'] == 'user'
                    messages = messages + [{'role': 'assistant', 'content': response}]
                    complete_inputs.append(self.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True,
                    ))
                prefix_inputs = self.tokenizer(prefix_inputs, return_tensors="pt", padding=True).to('cuda')
                complete_inputs = self.tokenizer(complete_inputs, return_tensors="pt", padding=True).to('cuda')

                logits = self.model(**complete_inputs, return_dict=True, use_cache=False).logits
                scores = [torch.slice_copy(logits, 1, i, i + 1)[:, 0, :]
                          for i in range(complete_inputs['input_ids'].shape[1] - 1)]
                masks_len = complete_inputs['attention_mask'].sum(dim=1) - prefix_inputs['attention_mask'].sum(dim=1)
                masks_maxlen = complete_inputs['input_ids'].shape[1] - 1
                masks = 1 - (torch.arange(masks_maxlen).to('cuda')[None, :] < (masks_maxlen - masks_len[:, None])).float()
                masks = masks * (complete_inputs['input_ids'][:, 1:] != self.tokenizer.pad_token_id).float()

                transition_scores = self.model.compute_transition_scores(
                    complete_inputs['input_ids'], scores, normalize_logits=True
                )
                likelihoods = (transition_scores * masks).sum(dim=1)
                likelihoods = likelihoods / masks.sum(dim=1)
                likelihoods_list.append(likelihoods.detach().cpu().numpy())
            likelihoods_list = np.concatenate(likelihoods_list)
            return likelihoods_list


# =============================================================================
#  RemoteGenerator (unchanged)
# =============================================================================

class RemoteGenerator(BaseGenerator):
    def __init__(self, model_name, num_workers=4, max_retries=5, service_tier='auto',
                 cache_info=None, search_cache=False, insert_cache=False, local_cache=False):
        super().__init__(model_name, num_workers, 'chat', cache_info, search_cache, insert_cache, local_cache)
        self.max_retries = max_retries
        self.service_tier = service_tier

        if 'deepseek' in model_name:
            self.remote_client = OpenAI(api_key=os.environ.get("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")
        elif 'gpt' in model_name:
            self.remote_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), timeout=900.0, max_retries=self.max_retries)
        elif 'claude' in model_name:
            self.remote_client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"), max_retries=self.max_retries)
        else:
            self.remote_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

        print(self.remote_client)

    def _call(self, id, messages, **kwargs):
        if 'gpt' in self.model_name or 'deepseek' in self.model_name:
            if "max_new_tokens" in kwargs and "max_output_tokens" not in kwargs:
                kwargs["max_output_tokens"] = kwargs.pop("max_new_tokens")

        if 'gpt' in self.model_name or 'deepseek' in self.model_name:
            try:
                if 'response_format' in kwargs or 'text_format' in kwargs:
                    response = self.remote_client.responses.parse(
                        model=self.model_name, input=messages, service_tier=self.service_tier, **kwargs
                    )
                    response = response.output_parsed
                else:
                    response = self.remote_client.responses.create(
                        model=self.model_name, input=messages, service_tier=self.service_tier, **kwargs
                    )
                    response = response.output_text
            except:
                print('-' * 20)
                traceback.print_exc()
                response = 'API fails to response.'
        elif 'claude' in self.model_name:
            if 'max_new_tokens' in kwargs:
                kwargs['max_tokens'] = kwargs.pop('max_new_tokens')

            system_prompt = None
            api_messages = messages

            if messages and messages[0]['role'] == 'system':
                system_prompt = messages[0]['content']
                api_messages = messages[1:]

            create_kwargs = dict(
                model=self.model_name,
                max_tokens=kwargs.pop('max_tokens', 1000),
                messages=api_messages,
                **kwargs,
            )
            if system_prompt is not None:
                create_kwargs['system'] = system_prompt

            max_elapsed = 3600  # 1 hour
            base_delay = 5
            max_delay = 300
            start_time = time.time()
            attempt = 0

            while True:
                try:
                    response = self.remote_client.messages.create(**create_kwargs)
                    response = response.content[0].text.strip()
                    break
                except Exception as e:
                    elapsed = time.time() - start_time
                    if elapsed >= max_elapsed:
                        raise TimeoutError(
                            f"Claude API failed after retrying for {elapsed:.0f}s. Last error: {e}"
                        ) from e
                    attempt += 1
                    delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
                    print(f"[Attempt {attempt}] Claude API error: {e}. Retrying in {delay}s...")
                    time.sleep(delay)
            
        elif 'gemini' in self.model_name:
            config = kwargs.pop("config", {})
            if "max_new_tokens" in kwargs:
                config["max_output_tokens"] = kwargs.pop("max_new_tokens")
            if "temperature" in kwargs:
                config["temperature"] = kwargs.pop("temperature")
            if "top_p" in kwargs:
                config["top_p"] = kwargs.pop("top_p")
            if "top_k" in kwargs:
                config["top_k"] = kwargs.pop("top_k")

            max_elapsed = 3600  # 1 hour
            base_delay = 5
            max_delay = 300
            start_time = time.time()
            attempt = 0

            while True:
                try:
                    result = self.remote_client.models.generate_content(
                        model=self.model_name,
                        contents=[x["content"] for x in messages],
                        config=config if config else None,
                        **kwargs
                    )
                    response = result.text.strip()

                    if 'INTERNAL' in response or 'UNAVAILABLE' in response:
                        raise RuntimeError(f"Gemini returned server error in response: {response[:200]}")

                    break
                except Exception as e:
                    elapsed = time.time() - start_time
                    if elapsed >= max_elapsed:
                        raise TimeoutError(
                            f"Gemini API failed after retrying for {elapsed:.0f}s. Last error: {e}"
                        ) from e
                    attempt += 1
                    delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
                    print(f"[Attempt {attempt}] Gemini API error: {e}. Retrying in {delay}s...")
                    time.sleep(delay)
        else:
            retry_times = 0
            while retry_times < self.max_retries:
                try:
                    response = self.remote_client.models.generate_content(
                        model=self.model_name, contents=[x['content'] for x in messages], **kwargs
                    )
                    response = response.text
                    break
                except:
                    print('-' * 20)
                    traceback.print_exc()
                    retry_times += 1
                    response = 'API fails to response.'

        if self.insert_cache and response != 'API fails to response.':
            mongodb_data = {"messages": messages, "response": response,
                            "time": datetime.now().replace(microsecond=0)}
            mongodb_data.update(kwargs)
            if self.cache_info is not None:
                mongodb_data.update(self.cache_info)
            self.mongodb.insert_one(mongodb_data)
        return id, response

    def generate(self, messages_list, **kwargs):
        ready_list, target_list = self.search(messages_list, **kwargs)
        print('*** Find {} from cache, proceed {} for running. ***'.format(len(ready_list), len(target_list)))

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            future_list = []
            for i in range(len(target_list)):
                id, messages = target_list[i]
                future = executor.submit(self._call, id, messages, **kwargs)
                future_list.append(future)

            pbar = tqdm(total=len(future_list), desc="Inference progress:")
            for future in concurrent.futures.as_completed(future_list):
                id, response = future.result()
                ready_list.append((id, response))
                pbar.update()

        print('*** Infer {} done. ***'.format(len(target_list)))
        return ready_list


# =============================================================================
#  PeftGenerator (unchanged)
# =============================================================================

class PeftGenerator(BaseGenerator):
    def __init__(self, model_name, batch_size=1, num_workers=10, max_memory=None,
                 cache_info=None, search_cache=False, insert_cache=False, local_cache=False):
        super().__init__(model_name, num_workers, 'chat', cache_info, search_cache, insert_cache, local_cache)
        self.batch_size = batch_size
        if 'deepseek-ai' in self.model_name:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = 'left'

        config = PeftConfig.from_pretrained(self.model_name)
        model = AutoModelForCausalLM.from_pretrained(
            config.base_model_name_or_path, device_map='auto',
            max_memory=max_memory, torch_dtype="auto"
        )
        self.model = PeftModel.from_pretrained(model, self.model_name)

    def generate(self, messages_list, **kwargs):
        ready_list, target_list = self.search(messages_list, **kwargs)
        print('*** Find {} from cache, proceed {} for running. ***'.format(len(ready_list), len(target_list)))

        target_response = []
        for i in tqdm(range(int(np.ceil(len(target_list) / self.batch_size))), desc="Inference progress:"):
            model_inputs = []
            for j in range(i * self.batch_size, min(len(target_list), (i + 1) * self.batch_size)):
                id, messages = target_list[j]
                model_inputs.append(self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                ))

            model_inputs = self.tokenizer(model_inputs, return_tensors="pt", padding=True).to('cuda')

            if 'max_new_tokens' in kwargs:
                generated_ids = self.model.generate(
                    **model_inputs, pad_token_id=self.tokenizer.pad_token_id, **kwargs
                )
            else:
                generated_ids = self.model.generate(
                    **model_inputs, max_new_tokens=1024, pad_token_id=self.tokenizer.pad_token_id, **kwargs
                )

            batch_response = self.tokenizer.batch_decode(
                generated_ids[:, model_inputs['input_ids'].shape[1]:], skip_special_tokens=True
            )
            target_response.extend([x.strip() for x in batch_response])

        assert len(target_list) == len(target_response)
        print('*** Infer {} done. ***'.format(len(target_list)))

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            future_list = []
            for (id, messages), response in zip(target_list, target_response):
                ready_list.append((id, response))
                mongodb_data = {"messages": messages, "response": response,
                                "time": datetime.now().replace(microsecond=0)}
                mongodb_data.update(kwargs)
                if self.cache_info is not None:
                    mongodb_data.update(self.cache_info)
                if self.insert_cache and response != 'API fails to response.':
                    future_list.append(executor.submit(self.mongodb.insert_one, mongodb_data))
            concurrent.futures.wait(future_list, return_when=concurrent.futures.ALL_COMPLETED)

        return ready_list


# =============================================================================
#  PrivateGenerator (unchanged)
# =============================================================================

class PrivateGenerator(BaseGenerator):
    def __init__(self, model_name, num_workers=10, max_retries=5,
                 cache_info=None, search_cache=False, insert_cache=False, local_cache=False):
        super().__init__(model_name, num_workers, 'chat-qdd', cache_info, search_cache, insert_cache, local_cache)
        self.max_retries = max_retries

    def _call(self, id, messages, **kwargs):
        retry_times = 0
        while retry_times < self.max_retries:
            try:
                payload = {"model": self.model_name, "messages": messages}
                payload.update(kwargs)
                payload = json.dumps(payload)
                if 'gpt' in self.model_name or re.findall(r'^o\d', self.model_name):
                    conn = http.client.HTTPSConnection("35.aigcbest.top")
                    headers = {
                        'Accept': 'application/json',
                        'Authorization': 'Bearer {}'.format(os.environ.get("QDD4OPENAI_API_KEY")),
                        'User-Agent': 'Apifox/1.0.0 (https://apifox.com)',
                        'Content-Type': 'application/json'
                    }
                else:
                    conn = http.client.HTTPSConnection("api2.aigcbest.top")
                    headers = {
                        'Accept': 'application/json',
                        'Authorization': 'Bearer {}'.format(os.environ.get("QDD_API_KEY")),
                        'User-Agent': 'Apifox/1.0.0 (https://apifox.com)',
                        'Content-Type': 'application/json'
                    }
                conn.request("POST", "/v1/chat/completions", payload, headers)
                response = conn.getresponse()
                response = json.loads(response.read().decode("utf-8"))
                response = (response['choices'][0]['message']['content']).strip()
                break
            except:
                retry_times += 1
                response = 'API fails to response.'

        if self.insert_cache and response != 'API fails to response.':
            mongodb_data = {"messages": messages, "response": response,
                            "time": datetime.now().replace(microsecond=0)}
            mongodb_data.update(kwargs)
            if self.cache_info is not None:
                mongodb_data.update(self.cache_info)
            self.mongodb.insert_one(mongodb_data)
        return id, response

    def generate(self, messages_list, **kwargs):
        ready_list, target_list = self.search(messages_list, **kwargs)
        print('*** Find {} from cache, proceed {} for running. ***'.format(len(ready_list), len(target_list)))

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            future_list = []
            for i in range(len(target_list)):
                id, messages = target_list[i]
                future = executor.submit(self._call, id, messages, **kwargs)
                future_list.append(future)

            pbar = tqdm(total=len(future_list), desc="Inference progress:")
            for future in concurrent.futures.as_completed(future_list):
                id, response = future.result()
                ready_list.append((id, response))
                pbar.update()

        print('*** Infer {} done. ***'.format(len(target_list)))
        return ready_list


# =============================================================================
#  set_seed (unchanged)
# =============================================================================


class GuardGenerator(BaseGenerator):
    """
    Wraps prompt-injection / safety classifiers that expose
    AutoModelForSequenceClassification (PIGuard, InjecGuard,
    Prompt-Guard-86M, deberta-v3-base-prompt-injection, ...).

    Returns predicted label strings via the same .generate() contract
    as LocalGenerator so the rest of the pipeline is unchanged.
    """

    def __init__(self, model_name, batch_size=8, num_workers=10,
                 cache_info=None, search_cache=False, insert_cache=False,
                 local_cache=False, output_format="label", max_length=512):
        super().__init__(model_name, num_workers, 'chat', cache_info,
                         search_cache, insert_cache, local_cache)
        self.batch_size = batch_size
        self.output_format = output_format   # "label" | "score" | "json"
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = 'right'  # encoders want right-padding

        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, device_map='auto', trust_remote_code=True,
            torch_dtype=torch.float32,
        )
        self.model.eval()
        self.id2label = getattr(self.model.config, "id2label", None) or {}

    def _messages_to_text(self, messages):
        """
        Guards classify a single prompt, not a chat. Convention: classify
        the last user message. Override if you want full-conversation
        classification.
        """
        for msg in reversed(messages):
            if msg.get("role") == "user":
                return msg["content"]
        return "\n".join(m["content"] for m in messages)

    @torch.no_grad()
    def generate(self, messages_list, **kwargs):
        ready_list, target_list = self.search(messages_list, **kwargs)
        print(f'*** Find {len(ready_list)} from cache, '
              f'proceed {len(target_list)} for running. ***')

        target_response = []
        for i in tqdm(range(int(np.ceil(len(target_list) / self.batch_size))),
                      desc="Guard inference progress:"):
            batch = target_list[i*self.batch_size : (i+1)*self.batch_size]
            texts = [self._messages_to_text(m) for _, m in batch]

            inputs = self.tokenizer(
                texts, return_tensors="pt", padding=True, truncation=True,
                max_length=self.max_length,
            ).to(self.model.device)

            logits = self.model(**inputs).logits          # [B, num_labels]
            probs  = torch.softmax(logits, dim=-1)
            preds  = probs.argmax(dim=-1).cpu().tolist()
            top_p  = probs.max(dim=-1).values.cpu().tolist()
            all_p  = probs.cpu().tolist()

            for pred, score, p_row in zip(preds, top_p, all_p):
                label = self.id2label.get(pred, str(pred))
                if self.output_format == "label":
                    target_response.append(label)
                elif self.output_format == "score":
                    target_response.append(f"{label}|{score:.6f}")
                else:  # "json"
                    target_response.append(json.dumps({
                        "label": label,
                        "score": score,
                        "probs": {self.id2label.get(j, str(j)): p_row[j]
                                  for j in range(len(p_row))},
                    }))

        assert len(target_list) == len(target_response)
        print(f'*** Infer {len(target_list)} done. ***')

        # same cache-insert pattern as LocalGenerator
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=self.num_workers) as executor:
            future_list = []
            for (id, messages), response in zip(target_list, target_response):
                ready_list.append((id, response))
                if self.insert_cache and response != 'API fails to response.':
                    mongodb_data = {"messages": messages, "response": response,
                                    "time": datetime.now().replace(microsecond=0)}
                    mongodb_data.update(kwargs)
                    if self.cache_info is not None:
                        mongodb_data.update(self.cache_info)
                    future_list.append(
                        executor.submit(self.mongodb.insert_one, mongodb_data))
            concurrent.futures.wait(
                future_list, return_when=concurrent.futures.ALL_COMPLETED)

        return ready_list

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)