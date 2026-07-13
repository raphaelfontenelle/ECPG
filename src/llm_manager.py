"""
LLM Manager - UPDATED VERSION
- Softer mutation (not "significant" variation)
- "Controller" terminology (not "RL policy")
- LLM video analysis capability
- Send full video to LLM
- WITH VISION SUPPORT and CORRECT PROMPT NAMING (gen/pop/iter)
- NEW: Aggressive mutation method
- FIXED: Image attachment for Claude and OpenAI
"""

import os
import re
import base64
from typing import Dict, Optional, List
from dotenv import load_dotenv
import anthropic
import openai
#import google.generativeai as genai
from PIL import Image
import config
import datetime
import cv2
import numpy as np

from timeout_wrapper import TimeoutWrapper, TimeoutException


# Load environment variables from .env file
load_dotenv()


class LLMManager:
    def __init__(self, provider: str, model_key: str):
        """
        Initialize LLM provider with specific model
        
        Args:
            provider: 'claude', 'openai', or 'gemini'
            model_key: Model key from config (e.g., 'sonnet', 'opus', 'gpt4', 'flash')
        """
        self.provider = provider.lower()
        self.model_key = model_key
        self.model_info = config.AVAILABLE_LLMS[self.provider]['models'][model_key]
        self.model_id = self.model_info['model_id']
        self._setup_client()
        
        # Create prompts directory if saving is enabled
        if config.SAVE_PROMPTS_AND_FEEDBACK:
            print(f"[LLM MANAGER DEBUG] Creating prompts dir: {config.PROMPTS_DIR}")
            print(f"[LLM MANAGER DEBUG] Absolute path: {os.path.abspath(config.PROMPTS_DIR)}")
            os.makedirs(config.PROMPTS_DIR, exist_ok=True)
    
    def _setup_client(self):
        # Modelos locais nao precisam de API key
        if self.provider == 'qwen3-vl':
            from qwen3_vl_manager import Qwen3VLManager
            model_path = self.model_info.get('model_path', 'D:/models/qwen3-vl-8b')
            # Pass prompts_dir from config to avoid creating prompts in root directory
            self.client = Qwen3VLManager(
                model_path=model_path,
                save_prompts=config.SAVE_PROMPTS_AND_FEEDBACK,
                prompts_dir=config.PROMPTS_DIR
            )
            return
        
        # Ollama local server
        if self.provider == 'ollama':
            from ollama_wrapper import OllamaLLMWrapper
            print(f"[LLM MANAGER] Initializing Ollama with model: {self.model_id}")
            self.client = OllamaLLMWrapper(
                model=self.model_id,
                prompts_dir=config.PROMPTS_DIR
            )
            return
        
        """Setup the appropriate LLM client"""
        api_key_name = config.API_KEY_NAMES[self.provider]
        api_key = os.getenv(api_key_name)
        
        if not api_key:
            raise ValueError(f"{api_key_name} not found in environment")
        
        if self.provider == 'claude':
            self.client = anthropic.Anthropic(api_key=api_key)
            
        elif self.provider == 'openai':
            openai.api_key = api_key
            self.client = openai
            
        elif self.provider == 'gemini':
            # Importar API do Gemini
            import google.generativeai as genai
            
            # Configurar API
            genai.configure(api_key=api_key)
            model_name = self.model_id.replace('-latest', '')
            self.model = genai.GenerativeModel(model_name)
            
            # Client jaa" configurado acima
            self.client = genai
            
        else:
            raise ValueError(f"Unknown provider: {self.provider}")
    
    def _extract_python_code(self, text: str) -> str:
        """
        Extract Python code from LLM response
        Handles markdown code blocks and other formatting
        
        Args:
            text: Raw LLM response
            
        Returns:
            Clean Python code
        """
        text = text.strip()
        
        # Remove markdown code blocks
        if text.startswith('```'):
            first_newline = text.find('\n')
            if first_newline != -1:
                text = text[first_newline + 1:]
            else:
                text = text.replace('```python', '').replace('```', '')
        
        if text.endswith('```'):
            text = text[:text.rfind('```')]
        
        # CRITICAL FIX: Remove trailing % (Claude Haiku bug)
        # This must happen BEFORE rstrip because % might come after )
        # Example: "return int(action)%"
        text = text.strip()
        
        # Remove trailing % and other incomplete operators
        while text and text[-1] in '%/*+-&|^':
            text = text[:-1].rstrip()
        
        text = text.rstrip('`$ \t\n')
        
        # Try regex
        code_block_pattern = r'```(?:python)?\s*(.*?)```'
        matches = re.findall(code_block_pattern, text, re.DOTALL)
        
        if matches:
            return matches[0].strip()
        
        return text.strip()
    
    def _load_image_as_base64(self, image_path: str) -> str:
        """Load image and convert to base64"""
        try:
            with open(image_path, 'rb') as f:
                return base64.b64encode(f.read()).decode('utf-8')
        except Exception as e:
            print(f"Warning: Could not load image {image_path}: {e}")
            return ""
    
    def _load_video_as_base64(self, video_path: str) -> str:
        """Load video and convert to base64"""
        try:
            with open(video_path, 'rb') as f:
                return base64.b64encode(f.read()).decode('utf-8')
        except Exception as e:
            print(f"Warning: Could not load video {video_path}: {e}")
            return ""
    
    def _supports_vision(self) -> bool:
        """Check if current model supports vision"""
        vision_models = {
            'claude': ['sonnet', 'opus'],  # Claude Sonnet/Opus support vision
            'openai': ['gpt4o', 'gpt4', 'gpt4o-mini'],   # GPT-4o and GPT-4 support vision
            'gemini': ['pro', 'flash', 'flash-lite'],  # Gemini 2.5 supports vision
            'qwen3-vl': ['base']  # Qwen3-VL supports vision
        }
        return self.model_key in vision_models.get(self.provider, [])
    
    def _supports_video(self) -> bool:
        """Check if current model supports video"""
        video_models = {
            'claude': [],  # Claude doesn't support video yet
            'openai': [],  # OpenAI doesn't support video yet
            'gemini': ['pro', 'flash'],  # Gemini supports video
            'qwen3-vl': ['base'],  # Qwen3-VL supports video (via frames)
            'ollama': ['qwen3-vl:32b', 'qwen3-vl:8b']  # Ollama supports video via qwen models
        }
        return self.model_key in video_models.get(self.provider, [])
    
    def _extract_keyframes_from_video(self, video_path: str, num_frames: int = 5) -> List[str]:
        """
        Extract keyframes from video and save as temporary images
        
        Args:
            video_path: Path to video file
            num_frames: Number of keyframes to extract
            
        Returns:
            List of paths to saved keyframe images
        """
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"Warning: Could not open video {video_path}")
                return []
            
            # Get total frames
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames == 0:
                print(f"Warning: Video {video_path} has 0 frames")
                return []
            
            # Calculate frame indices to extract
            indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
            
            keyframe_paths = []
            base_dir = os.path.dirname(video_path)
            base_name = os.path.splitext(os.path.basename(video_path))[0]
            
            for i, idx in enumerate(indices):
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    # Save frame as PNG
                    frame_path = os.path.join(base_dir, f"{base_name}_keyframe_{i}.png")
                    cv2.imwrite(frame_path, frame)
                    keyframe_paths.append(frame_path)
            
            cap.release()
            return keyframe_paths
            
        except Exception as e:
            print(f"Warning: Error extracting keyframes from {video_path}: {e}")
            return []
    
    
    def _save_prompt_and_response(self, prompt: str, response: str, prompt_type: str, 
                                  gen_num: int, pop_num: int, iteration: Optional[int] = None,
                                  media_paths: Optional[List[str]] = None,
                                  media_type: str = "images"):
        """
        Save prompt and response to files with correct naming
        
        Args:
            prompt: The prompt text
            response: The LLM response
            prompt_type: Type of prompt ('initial_policy', 'improve_policy', 'fix_error', 'variation', 'analyze_video')
            gen_num: Generation number
            pop_num: Population number
            iteration: Iteration number (None for initial policy)
            media_paths: Optional list of media paths (images/videos) attached
            media_type: Type of media ('images' or 'video')
        """
        if not config.SAVE_PROMPTS_AND_FEEDBACK:
            return
        
        # Generate timestamp
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Generate filename based on context
        if iteration is None:
            # Initial policy or variation: gen0_pop0_initial_policy
            base_name = f"{timestamp}_gen{gen_num}_pop{pop_num}_{prompt_type}"
        else:
            # Improvement iteration: gen0_pop0_iter1_improve
            base_name = f"{timestamp}_gen{gen_num}_pop{pop_num}_iter{iteration}_{prompt_type}"
        
        # Save prompt
        prompt_file = os.path.join(config.PROMPTS_DIR, f"{base_name}_prompt.txt")
        with open(prompt_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"PROMPT TYPE: {prompt_type}\n")
            f.write(f"MODEL: {self.model_info['name']} ({self.provider})\n")
            f.write(f"GENERATION: {gen_num}\n")
            f.write(f"POPULATION: {pop_num}\n")
            if iteration is not None:
                f.write(f"ITERATION: {iteration}\n")
            f.write(f"TIMESTAMP: {timestamp}\n")
            f.write("=" * 80 + "\n\n")
            f.write(prompt)
            
            # Add media information if present
            if media_paths:
                f.write("\n\n" + "=" * 80 + "\n")
                f.write(f"\n{media_type.upper()} ATTACHED: {len(media_paths)}\n")
                for i, media_path in enumerate(media_paths, 1):
                    f.write(f"  {i}. {media_path}\n")
        
        # Save response
        response_file = os.path.join(config.PROMPTS_DIR, f"{base_name}_response.txt")
        with open(response_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"RESPONSE FROM: {self.model_info['name']}\n")
            f.write(f"TIMESTAMP: {timestamp}\n")
            f.write("=" * 80 + "\n\n")
            f.write(response)
        
        # Copy media to prompts directory if present
        if media_paths and config.SAVE_PROMPTS_AND_FEEDBACK:
            for i, media_path in enumerate(media_paths):
                if os.path.exists(media_path):
                    import shutil
                    media_ext = os.path.splitext(media_path)[1]
                    dest_path = os.path.join(
                        config.PROMPTS_DIR, 
                        f"{base_name}_{media_type}{i+1}{media_ext}"
                    )
                    shutil.copy2(media_path, dest_path)
    
    def generate(self, prompt: str, image_paths: Optional[List[str]] = None,
                video_path: Optional[str] = None,
                reference_video_path: Optional[str] = None,
                gen_num: int = 0, pop_num: int = 0, iteration: Optional[int] = None,
                prompt_type: str = "general") -> str:
        """
        Generate code using the LLM (with optional images OR video OR dual-video)
        
        Args:
            prompt: Text prompt
            image_paths: Optional paths to images (for keyframes)
            video_path: Optional path to current policy video
            reference_video_path: Optional path to reference video (for dual-video)
            gen_num: Generation number
            pop_num: Population number
            iteration: Iteration number
            prompt_type: Type of prompt for logging
            
        Returns:
            Generated code
        """
        try:
            # Determine media type
            media_paths = None
            media_type = "images"
            
            # DEBUG: Mostrar valores recebidos
            print(f"    [DEBUG generate()] reference_video_path={reference_video_path}")
            print(f"    [DEBUG generate()] video_path={video_path}")
            print(f"    [DEBUG generate()] supports_video={self._supports_video()}")
            
            # DUAL-VIDEO: If both reference and current video exist
            if reference_video_path and video_path and self._supports_video():
                ref_exists = os.path.exists(reference_video_path)
                curr_exists = os.path.exists(video_path)
                print(f"    [DEBUG generate()] ref_exists={ref_exists}, curr_exists={curr_exists}")
                
                if ref_exists and curr_exists:
                    media_paths = [reference_video_path, video_path]  # Reference FIRST, then current
                    media_type = "video"
                    print(f"    [DUAL-VIDEO]  Using reference + current")
                elif curr_exists:
                    # Fallback to single video if reference doesn't exist
                    media_paths = [video_path]
                    media_type = "video"
                    print(f"    [SINGLE-VIDEO]  Reference demo not found at: {reference_video_path}")
                    print(f"    [SINGLE-VIDEO] aa Using current video only")
                else:
                    print(f"    [ERROR] Current video not found: {video_path}")
            # SINGLE VIDEO: Only current policy video
            elif video_path and self._supports_video():
                print(f"    [DEBUG] Single video mode: {video_path}")
                if os.path.exists(video_path):
                    media_paths = [video_path]
                    media_type = "video"
            # IMAGES: Keyframes from video
            elif image_paths and self._supports_vision():
                media_paths = image_paths
                media_type = "images"
            
            print(f"    [DEBUG] Final media_paths: {media_paths}")
            print(f"    [DEBUG] Media type: {media_type}")
            
            # Generate based on provider
            if self.provider == 'claude':
                response_text = self._generate_claude(prompt, media_paths, media_type)
            elif self.provider == 'qwen3-vl':
                response_text = self._generate_qwen3vl(prompt, media_paths, media_type)
            elif self.provider == 'ollama':
                response_text = self._generate_ollama(prompt, media_paths, media_type)
            elif self.provider == 'openai':
                response_text = self._generate_openai(prompt, media_paths, media_type)
            elif self.provider == 'gemini':
                response_text = self._generate_gemini(prompt, media_paths, media_type)
            else:
                raise ValueError(f"Unknown provider: {self.provider}")
            
            # Save prompt and response
            self._save_prompt_and_response(
                prompt, response_text, prompt_type, 
                gen_num, pop_num, iteration,
                media_paths=media_paths,
                media_type=media_type
            )
            
            # Extract code
            code = self._extract_python_code(response_text)
            return code
            
        except Exception as e:
            raise Exception(f"LLM generation error: {str(e)}")
    
    def _generate_claude(self, prompt: str, media_paths: Optional[List[str]] = None,
                        media_type: str = "images") -> str:
        """Generate with Claude (images only, no video support yet)
        FIXED: Properly attach images"""
        if media_paths and media_type == "images":
            # With images
            content = [{"type": "text", "text": prompt}]
            for img_path in media_paths:
                img_b64 = self._load_image_as_base64(img_path)
                if img_b64:
                    # [OK] FIXED: Use proper image format for Claude
                    content.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": img_b64
                        }
                    })
            
            message = self.client.messages.create(
                model=self.model_id,
                max_tokens=8192,
                messages=[{"role": "user", "content": content}]
            )
            return message.content[0].text
        else:
            # Text only
            message = self.client.messages.create(
                model=self.model_id,
                max_tokens=8192,
                messages=[{"role": "user", "content": prompt}]
            )
            return message.content[0].text
    
    def _generate_openai(self, prompt: str, media_paths: Optional[List[str]] = None,
                        media_type: str = "images") -> str:
        """Generate with OpenAI (images only, no video support yet)
        FIXED: Support for all GPT-4 vision models"""
        # [OK] FIXED: Check if model supports vision (not just gpt4o)
        if media_paths and media_type == "images" and self._supports_vision():
            # With images
            content = [{"type": "text", "text": prompt}]
            for img_path in media_paths:
                img_b64 = self._load_image_as_base64(img_path)
                if img_b64:
                    content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{img_b64}"
                        }
                    })
            
            response = self.client.chat.completions.create(
                model=self.model_id,
                messages=[{"role": "user", "content": content}],
                max_tokens=4096
            )
            return response.choices[0].message.content
        else:
            # Text only
            response = self.client.chat.completions.create(
                model=self.model_id,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=4096
            )
            return response.choices[0].message.content
    
    def _generate_gemini(self, prompt: str, media_paths: Optional[List[str]] = None,
                        media_type: str = "images") -> str:
        """Generate with Gemini (supports both images AND video - INCLUDING DUAL VIDEO)"""
        print(f"    [DEBUG _generate_gemini] media_paths={media_paths}, media_type={media_type}")
        
        if media_paths:
            if media_type == "video":
                import google.generativeai as genai
                import time
                
                print(f"    [DEBUG] Loading {len(media_paths)} video(s) for Gemini")
                parts = []
                
                # Support for MULTIPLE videos (dual-video: reference + current)
                for i, video_path in enumerate(media_paths):
                    print(f"    [VIDEO {i+1}/{len(media_paths)}] Loading: {video_path}")
                    
                    if not os.path.exists(video_path):
                        print(f"    [ERROR] Video file not found: {video_path}")
                        continue
                    
                    # Upload video file to Gemini
                    print(f"    [VIDEO {i+1}] Uploading to Gemini...")
                    video_file = genai.upload_file(path=video_path)
                    print(f"    [VIDEO {i+1}] Upload complete: {video_file.uri}")
                    
                    # CRITICAL: Wait for video to be processed
                    print(f"    [VIDEO {i+1}] Waiting for processing...")
                    max_wait = 60  # Maximum 60 seconds
                    waited = 0
                    while video_file.state.name == "PROCESSING":
                        if waited >= max_wait:
                            print(f"    [WARNING] Video {i+1} timeout after {max_wait}s, skipping")
                            break
                        time.sleep(2)
                        waited += 2
                        video_file = genai.get_file(video_file.name)
                        print(f"    [VIDEO {i+1}] State: {video_file.state.name} ({waited}s elapsed)")
                    
                    if video_file.state.name != "ACTIVE":
                        print(f"    [ERROR] Video {i+1} not ACTIVE (state: {video_file.state.name}), skipping")
                        continue
                    
                    print(f"    [VIDEO {i+1}] Ready! State: ACTIVE")
                    
                    # Add video to parts
                    parts.append(video_file)
                    
                    # Add label for this video
                    if len(media_paths) == 2:  # Dual-video mode
                        if i == 0:
                            parts.append("REFERENCE VIDEO: Well-trained agent behavior\n\n")
                        else:
                            parts.append("CURRENT POLICY VIDEO: Your policy's current behavior\n\n")
                
                print(f"    [DEBUG] Total parts created: {len(parts)} (before adding prompt)")
                
                # Add main prompt last
                parts.append(prompt)
                
                print(f"    [DEBUG] Final parts count: {len(parts)}")
                print(f"    [DEBUG] Calling Gemini API...")
                
                print(f"    [DEBUG] Calling Gemini API with {config.LLM_API_TIMEOUT}s timeout...")
                
                try:
                    response = TimeoutWrapper.call_with_timeout(
                        self.model.generate_content,
                        config.LLM_API_TIMEOUT,
                        contents=parts
                    )
                    print(f"    [DEBUG] Gemini API response received")
                    return response.text
                except TimeoutException as e:
                    error_msg = f"Gemini API timeout after {config.LLM_API_TIMEOUT}s"
                    print(f"    [ERROR] {error_msg}")
                    raise Exception(error_msg)
                
            elif media_type == "images":
                import google.generativeai as genai
                from PIL import Image
                
                parts = [prompt]
                for img_path in media_paths:
                    img = Image.open(img_path)
                    parts.append(img)
                
                print(f"    [DEBUG] Calling Gemini API (images) with {config.LLM_API_TIMEOUT}s timeout...")
                try:
                    response = TimeoutWrapper.call_with_timeout(
                        self.model.generate_content,
                        config.LLM_API_TIMEOUT,
                        contents=parts
                    )
                    return response.text
                except TimeoutException as e:
                    raise Exception(f"Gemini timeout (images): {e}")
        else:
            # Texto puro - COM TIMEOUT
            try:
                response = TimeoutWrapper.call_with_timeout(
                    self.model.generate_content,
                    config.LLM_API_TIMEOUT,
                    prompt
                )
                return response.text
            except TimeoutException as e:
                raise Exception(f"Gemini timeout (text): {e}")
        
    
    def _generate_qwen3vl(self, prompt: str, media_paths: Optional[List[str]] = None,
                         media_type: str = "images") -> str:
        """Generate with Qwen3-VL (local model, supports images/video via frames)"""
        if media_paths:
            if media_type == "video":
                # Para vdeo, extrair frames e processar
                all_frames = []
                for video_path in media_paths:
                    # Usar configuracao de config.py (default: 20 frames)
                    num_frames = getattr(config, 'NUM_FRAMES_PER_VIDEO', 20)
                    frames = self._extract_keyframes_from_video(video_path, num_frames=num_frames)
                    all_frames.extend(frames)
                
                print(f"    [QWEN3-VL] Analyzing {len(all_frames)} frames from {len(media_paths)} video(s)...")
                response = self.client.analyze_frames(all_frames, prompt)
                
                # Limpar frames temporrios
                for frame in all_frames:
                    if os.path.exists(frame):
                        os.remove(frame)
                
                return response
            
            elif media_type == "images":
                # Para imagens diretas
                print(f"    [QWEN3-VL] Analyzing {len(media_paths)} images...")
                response = self.client.analyze_frames(media_paths, prompt)
                return response
        else:
            # Texto puro - Qwen3-VL pode processar texto tambm
            print(f"    [QWEN3-VL] Text-only generation...")
            # Para texto puro, usar uma lista vazia de frames
            response = self.client.analyze_frames([], prompt)
            return response
    
    def _generate_ollama(self, prompt: str, media_paths: Optional[List[str]] = None,
                         media_type: str = "images") -> str:
        """Generate with Ollama (local server, supports images/video via OllamaLLMWrapper)"""
        if media_paths:
            if media_type == "video":
                # Para video, extrair frames e processar
                all_frames = []
                for video_path in media_paths:
                    num_frames = getattr(config, 'NUM_FRAMES_PER_VIDEO', 20)
                    frames = self._extract_keyframes_from_video(video_path, num_frames=num_frames)
                    all_frames.extend(frames)
                
                print(f"    [OllamaLLM] Analyzing {len(all_frames)} frames from {len(media_paths)} video(s)...")
                response = self.client.generate(prompt, image_paths=all_frames)
                
                # Limpar frames temporarios
                for frame in all_frames:
                    if os.path.exists(frame):
                        os.remove(frame)
                
                return response
            
            elif media_type == "images":
                # Para imagens diretas
                print(f"    [OllamaLLM] Analyzing {len(media_paths)} images...")
                response = self.client.generate(prompt, image_paths=media_paths)
                return response
        else:
            # Texto puro
            print(f"    [OllamaLLM] Text-only generation...")
            response = self.client.generate(prompt)
            return response
    
    def generate_initial_policy(self, env_info: Dict, gen_num: int = 0, pop_num: int = 0) -> str:
        """
        Generate initial control policy (let LLM choose algorithm)
        
        Args:
            env_info: Dictionary with environment information
            gen_num: Generation number
            pop_num: Population number
            
        Returns:
            Generated policy code
        """
        # For Ollama, use direct method with validation
        if self.provider == 'ollama':
            print(f"[LLM MANAGER] Using Ollama's generate_initial_policy with validation")
            return self.client.generate_initial_policy(env_info, gen_num, pop_num)
        
        # For other providers, use generic method
        action_range = env_info['action_dims'] - 1 if env_info['action_dims'] > 0 else 0
        
        # STEP 1: Detect if discrete or continuous
        is_discrete = env_info['action_type'].lower() == 'discrete'
        
        # STEP 2: Build rich environment description
        env_description = "ENVIRONMENT INFORMATION:\n"
        env_description += f"- Name: {env_info['name']}\n"
        env_description += f"- Category: {env_info.get('category', 'Unknown')}\n"
        env_description += f"- Difficulty: {env_info.get('difficulty', 'Unknown')}\n"
        env_description += f"- Description: {env_info['description']}\n\n"
        
        # Add Action Space details with TABLE FORMAT
        if 'action_space_detail' in env_info:
            action_detail = env_info['action_space_detail']
            env_description += f"ACTION SPACE: {action_detail['type']}\n"
            env_description += "=" * 80 + "\n"
            env_description += f"{'Num':<5} {'Action':<40} {'Range':<15} {'Name':<10}\n"
            env_description += "-" * 80 + "\n"
            for action in action_detail['actions']:
                range_str = f"{action['min']} to {action['max']}"
                env_description += f"{action['num']:<5} {action['action']:<40} {range_str:<15} {action['name']:<10}\n"
            env_description += "=" * 80 + "\n\n"
        else:
            env_description += f"- Action Space: {env_info['action_type']} ({env_info['action_dims']} dimensions)\n"
            env_description += f"- Action Details: {env_info.get('action_info', 'N/A')}\n\n"
        
        # Add Observation Space details with TABLE FORMAT
        if 'observation_space_detail' in env_info:
            obs_detail = env_info['observation_space_detail']
            env_description += f"OBSERVATION SPACE: {obs_detail['type']}\n"
            env_description += "=" * 90 + "\n"
            env_description += f"{'Num':<5} {'Observation':<45} {'Name':<15} {'Type':<25}\n"
            env_description += "-" * 90 + "\n"
            # Show ALL observations (no limit)
            for obs in obs_detail['observations']:
                env_description += f"{obs['num']:<5} {obs['observation']:<45} {obs['name']:<15} {obs['unit']:<25}\n"
            env_description += "=" * 90 + "\n\n"
        else:
            env_description += f"- Observation Space: {env_info['obs_type']} ({env_info['obs_dims']} dimensions)\n"
            env_description += f"- Observation Details: {env_info.get('observation_info', 'N/A')}\n\n"
        
        # Add Reward info
        if 'reward_function' in env_info:
            reward_info = env_info['reward_function']
            env_description += "REWARD STRUCTURE:\n"
            env_description += f"  Goal: {reward_info.get('goal', 'Maximize reward')}\n"
            if 'formula' in reward_info:
                env_description += f"  Formula: {reward_info['formula']}\n"
            env_description += "\n"
        
        # STEP 3: Create SPECIFIC template based on discrete vs continuous
        if is_discrete:
            # EXPLICIT TEMPLATE FOR DISCRETE
            template_section = f"""
CRITICAL ACTION REQUIREMENTS FOR THIS ENVIRONMENT:
================================================================================
THIS ENVIRONMENT USES **DISCRETE ACTIONS**

You MUST return a SINGLE INTEGER from 0 to {action_range}.

CORRECT EXAMPLES:
  return 0          # Action 0
  return 1          # Action 1  
  return 2          # Action 2
  return int(action_choice)  # Convert to int if needed

WRONG EXAMPLES (WILL CAUSE ERRORS):
  return np.array([0.5, 0.3])      # [ERROR] NO ARRAYS!
  return [main_thrust, side_thrust] # [ERROR] NO LISTS!
  return np.array([action])         # [ERROR] NO ARRAYS!
  return action                     # [ERROR] Must be int, not float!

TEMPLATE:
================================================================================
import numpy as np
# Add other imports if needed

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        # Add any initialization needed (thresholds, gains, etc.)
    
    def __call__(self, state):
        # Extract state components
        # For {env_info['name']}, state has {env_info['obs_dims']} values
        
        # YOUR CONTROLLER LOGIC HERE
        # Use state information to choose ONE action
        
        # Example with simple rules:
        # if state[0] > 0:
        #     action = 1
        # else:
        #     action = 2
        
        # CRITICAL: Return MUST be a single integer (0 to {action_range})
        action = 0  # Replace with your logic
        return int(action)
================================================================================
"""
        else:
            # EXPLICIT TEMPLATE FOR CONTINUOUS
            template_section = f"""
CRITICAL ACTION REQUIREMENTS FOR THIS ENVIRONMENT:
================================================================================
THIS ENVIRONMENT USES **CONTINUOUS ACTIONS**

You MUST return a NumPy array with {env_info['action_dims']} values.

CORRECT EXAMPLES:
  return np.array([force1, force2])        # For 2D action space
  return np.array([thrust])                # For 1D action space
  return np.clip(action, -1.0, 1.0)       # Clipped array

WRONG EXAMPLES (WILL CAUSE ERRORS):
  return 0                # [ERROR] NO INTEGERS!
  return int(action)      # [ERROR] NO INTEGERS!
  return [force1, force2] # [ERROR] Must be numpy array!

TEMPLATE:
================================================================================
import numpy as np
# Add other imports if needed

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        # Add any initialization needed (PID gains, thresholds, etc.)
    
    def __call__(self, state):
        # Extract state components
        # For {env_info['name']}, state has {env_info['obs_dims']} values
        
        # YOUR CONTROLLER LOGIC HERE
        # Calculate action values based on state
        
        # Example with PID control:
        # error = target - state[0]
        # action1 = kp * error
        # action2 = kd * state[1]
        
        # CRITICAL: Return MUST be numpy array with {env_info['action_dims']} values
        action = np.zeros({env_info['action_dims']})  # Replace with your logic
        return action
================================================================================
"""
        
        # STEP 4: Build SINGLE prompt that includes everything
        prompt = (
            "You are an expert in control systems and algorithms.\n\n"
            "CRITICAL: Return ONLY valid Python code. No explanations, no markdown, no text before or after.\n"
            "SYNTAX REQUIREMENTS:\n"
            "- All parentheses must be balanced: ( ) [ ] { }\n"
            "- No trailing operators (%, +, -, *, /)\n"
            "- Complete all function calls properly\n"
            "- Test your code mentally before returning\n\n"
            "The code must start with 'import' statements and contain a complete Policy class.\n\n"
            f"{env_description}"
            "TASK:\n"
            "Design a controller for this environment. You can use ANY approach you think is best:\n"
            "- PID control\n"
            "- State machines\n"
            "- Heuristic rules\n"
            "- Mathematical models\n"
            "- Fuzzy logic\n"
            "- Any other control algorithm\n\n"
            "Implement your controller in the __call__ method of the Policy class below.\n\n"
            f"{template_section}"
            "\n"
            "REQUIREMENTS:\n"
            "1. Follow the template EXACTLY for action return type\n"
            "2. Use the observation (state) to make decisions\n"
            "3. Import any needed libraries at the top\n"
            "4. Be creative and use domain knowledge about the environment\n\n"
            "CRITICAL: Return ONLY the complete Python code for policy.py, starting with imports.\n"
            "No explanations, no markdown formatting (no ```python), just pure Python code.\n"
        )
        
        return self.generate(prompt, gen_num=gen_num, pop_num=pop_num, iteration=None, 
                           prompt_type="initial_policy")
    
    def _build_constraint_requirements_section(self, env_name: str) -> str:
        """Build requirements section based on constraints (if enabled)"""
        if not config.ENABLE_POLICY_QUALITY_CONSTRAINTS:
            return ""
        
        constraint_config = config.CONSTRAINT_CONFIGS.get(env_name, config.DEFAULT_CONSTRAINT_CONFIG)
        
        requirements = []
        requirements.append("=" * 80)
        requirements.append("CRITICAL MOVEMENT REQUIREMENTS")
        requirements.append("=" * 80)
        requirements.append("")
        requirements.append("These requirements are mandatory. Policies that fail will be rejected:")
        requirements.append("")
        
        if constraint_config.get('check_height', False):
            min_height = constraint_config['min_height']
            requirements.append(f"1. BODY HEIGHT: Average body height must be > {min_height}m")
            requirements.append("   - Body must stay elevated above ground")
            requirements.append("   - No dragging, sliding, or crawling allowed")
            requirements.append("   - Maintain upright posture throughout movement")
            requirements.append("")
        
        if constraint_config.get('check_joint_activity', False):
            max_inactive = constraint_config['max_inactive_joints']
            min_activity = constraint_config['min_joint_activity']
            requirements.append(f"2. JOINT ACTIVITY: All joints must be actively used")
            requirements.append(f"   - Maximum {max_inactive} joints can have low activity")
            requirements.append(f"   - Active joint defined as std deviation > {min_activity}")
            requirements.append("   - No frozen or locked joints allowed")
            requirements.append("")
        
        if constraint_config.get('check_symmetry', False):
            min_symmetry = constraint_config['min_symmetry']
            requirements.append(f"3. SYMMETRY: Movement must be coordinated")
            requirements.append(f"   - Symmetry score must be > {min_symmetry}")
            requirements.append("   - Left and right sides must work together")
            requirements.append("   - Balanced gait pattern required")
            requirements.append("")
        
        requirements.append("UNACCEPTABLE BEHAVIORS (will cause rejection):")
        requirements.append("- Body dragging on ground or staying too low")
        requirements.append("- Frozen or minimally-active joints")
        requirements.append("- Asymmetric movement (one side doing all work)")
        requirements.append("- Walking in place without forward progress")
        requirements.append("- Any behavior achieving high reward through unnatural movement")
        requirements.append("")
        requirements.append("=" * 80)
        requirements.append("")
        
        return "\n".join(requirements)
    
    def _build_problem_analysis_section(self, feedback: Dict, env_name: str) -> str:
        """Build analysis of previous iteration's problems"""
        if not config.ENABLE_POLICY_QUALITY_CONSTRAINTS:
            return ""
        
        analysis = []
        
        # Check if previous policy was rejected
        if feedback.get('rejected', False):
            analysis.append("=" * 80)
            analysis.append("PREVIOUS ITERATION WAS REJECTED")
            analysis.append("=" * 80)
            analysis.append(f"Reason: {feedback.get('rejection_reason', 'Unknown')}")
            analysis.append("")
            analysis.append("Your new policy MUST address this specific issue.")
            analysis.append("The previous approach did not meet minimum quality standards.")
            analysis.append("=" * 80)
            analysis.append("")
            return "\n".join(analysis)
        
        # Analyze metrics if available
        if 'metrics' not in feedback or not feedback['metrics']:
            return ""
        
        metrics = feedback['metrics']
        constraint_config = config.CONSTRAINT_CONFIGS.get(env_name, config.DEFAULT_CONSTRAINT_CONFIG)
        
        problems = []
        suggestions = []
        
        # Analyze height
        if constraint_config.get('check_height', False):
            min_height = constraint_config['min_height']
            avg_height = metrics.get('avg_height', 0)
            if avg_height < min_height * 1.2:  # Within 20% of limit
                problems.append(f"- Body height is low: {avg_height:.3f}m (target: >{min_height}m)")
                suggestions.append("  Increase body elevation to avoid ground contact")
        
        # Analyze joint activity
        if constraint_config.get('check_joint_activity', False):
            joint_activity = metrics.get('joint_activity', {})
            min_activity = constraint_config['min_joint_activity']
            low_joints = [k for k, v in joint_activity.items() if v < min_activity * 1.5]
            if low_joints:
                problems.append(f"- Low joint activity in: {', '.join(low_joints)}")
                suggestions.append("  Ensure all joints contribute actively to movement")
        
        # Analyze symmetry
        if constraint_config.get('check_symmetry', False):
            min_symmetry = constraint_config['min_symmetry']
            symmetry = metrics.get('symmetry_score', 1.0)
            if symmetry < min_symmetry * 1.1:  # Within 10% of limit
                problems.append(f"- Symmetry is low: {symmetry:.3f} (target: >{min_symmetry})")
                suggestions.append("  Improve coordination between left and right sides")
        
        if problems:
            analysis.append("=" * 80)
            analysis.append("ANALYSIS OF PREVIOUS ITERATION")
            analysis.append("=" * 80)
            analysis.append("")
            analysis.append("Issues detected:")
            analysis.extend(problems)
            analysis.append("")
            analysis.append("Suggestions for improvement:")
            analysis.extend(suggestions)
            analysis.append("")
            analysis.append("Focus on addressing these specific issues in the next iteration.")
            analysis.append("=" * 80)
            analysis.append("")
        
        return "\n".join(analysis)
    
    def improve_policy(self, current_code: str, feedback: Dict, env_info: Dict, 
                      video_path: Optional[str] = None,
                      gen_num: int = 0, pop_num: int = 0, iteration: int = 0) -> str:
        """
        Improve existing controller based on feedback (WITH DUAL-VIDEO SUPPORT)
        
        Args:
            current_code: Current policy code
            feedback: Execution feedback (rewards, errors, visual analysis, etc.)
            env_info: Environment information
            video_path: Optional path to current policy video
            gen_num: Generation number
            pop_num: Population number
            iteration: Iteration number
            
        Returns:
            Improved policy code
        """
        # Check if reference video exists for this environment (DUAL-VIDEO)
        reference_video_path = None
        if config.USE_DEMO_VIDEO:
            demo_path = config.get_demo_video_path(env_info['name'])
            if os.path.exists(demo_path):
                reference_video_path = demo_path
                print(f"    [DUAL-VIDEO] Using reference: {demo_path}")
            else:
                print(f"    [SINGLE-VIDEO] Reference not found: {demo_path}")
        
        # Build constraint requirements section (if enabled)
        constraint_section = self._build_constraint_requirements_section(env_info['name'])
        
        # Build problem analysis section (based on previous results)
        problem_analysis_section = self._build_problem_analysis_section(feedback, env_info['name'])
        
        # Build feedback section
        feedback_text = (
            "PERFORMANCE FEEDBACK:\n"
            f"- Average Reward: {feedback.get('avg', 'N/A')}\n"
            f"- Best Reward (this iteration): {feedback.get('best', 'N/A')}\n"
            f"- Best Reward (this population history): {feedback.get('best_historical', 'N/A')}\n"
            f"- BEST REWARD EVER (global best): {feedback.get('best_reward_ever', 'N/A')}\n"
            f"- Episode Rewards: {feedback.get('episode_rewards', [])}\n\n"
        )
        
        # Add objective metrics if available (only if flag is enabled)
        if config.SHOW_DETAILED_METRICS and 'metrics' in feedback and feedback['metrics']:
            from metrics_calculator import MetricsCalculator
            # Create a temporary calculator just for formatting (env_name not needed for formatting)
            temp_calc = MetricsCalculator(env_info['name'])
            metrics_text = temp_calc.format_metrics(feedback['metrics'])
            feedback_text += metrics_text + "\n"
        
        # Add visual feedback if available (from video analysis)
        has_visual_feedback = 'visual_feedback' in feedback and feedback['visual_feedback']
        has_reference_analysis = 'reference_demo_analysis' in feedback and feedback['reference_demo_analysis']
        
        if has_reference_analysis:
            feedback_text += "\n" + "="*70 + "\n"
            feedback_text += "REFERENCE DEMO BEHAVIOR (Well-trained agent):\n"
            feedback_text += feedback['reference_demo_analysis'] + "\n"
            feedback_text += "="*70 + "\n\n"
        
        if has_visual_feedback:
            feedback_text += "\n" + "="*70 + "\n"
            feedback_text += "YOUR CURRENT CONTROLLER BEHAVIOR:\n"
            feedback_text += feedback['visual_feedback'] + "\n"
            feedback_text += "="*70 + "\n\n"
        
        # [OK] FIX: Decide what media to use BEFORE building prompt
        use_video = video_path and self._supports_video()
        use_images = video_path and self._supports_vision() and not use_video
        keyframe_paths = []
        
        # HYBRID MODE FIX: If we have visual feedback, we already analyzed video
        # Don't try to pass videos to LLMs that don't support them
        if (has_visual_feedback or has_reference_analysis) and not self._supports_video():
            # Visual analysis already done, just use text descriptions
            if has_reference_analysis:
                feedback_text += "\nYOUR GOAL:\n"
                feedback_text += "Make your controller replicate the REFERENCE DEMO behavior shown above.\n"
                feedback_text += "Compare your current behavior with the reference and identify what needs to change.\n\n"
            use_video = False  # Don't try to attach videos
        # Adapt feedback text based on available media
        # ONLY mention dual-video if USE_DEMO_VIDEO is enabled AND reference exists
        elif use_video and reference_video_path and config.USE_DEMO_VIDEO:
            feedback_text += f"\nTWO VIDEOS ATTACHED:\n"
            feedback_text += "1. REFERENCE VIDEO: Well-trained agent behavior\n"
            feedback_text += "2. CURRENT POLICY VIDEO: Your controller's behavior\n"
            feedback_text += "Compare both to understand what improvements are needed!\n\n"
        elif use_video:
            feedback_text += f"\nVIDEO ATTACHED: Full episode recording is provided.\n"
            feedback_text += "Watch the video to see exactly what the controller is doing!\n\n"
        elif use_images:
            # Extract keyframes from video
            keyframe_paths = self._extract_keyframes_from_video(video_path, num_frames=5)
            if keyframe_paths:
                feedback_text += f"\nIMAGES ATTACHED: {len(keyframe_paths)} keyframes extracted from video.\n"
                feedback_text += "These images show the controller's behavior at different time points during the episode.\n\n"
        
        # Build rich environment description
        env_description = f"ENVIRONMENT: {env_info['name']}\n"
        env_description += f"DESCRIPTION: {env_info.get('description', 'No description available')}\n\n"
        
        # Add Action Space details if available
        if 'action_space_detail' in env_info:
            action_detail = env_info['action_space_detail']
            env_description += f"ACTION SPACE: {action_detail['type']}\n"
            env_description += "=" * 80 + "\n"
            env_description += f"{'Num':<5} {'Action':<40} {'Range':<15} {'Name':<10}\n"
            env_description += "-" * 80 + "\n"
            for action in action_detail['actions']:
                range_str = f"{action['min']} to {action['max']}"
                env_description += f"{action['num']:<5} {action['action']:<40} {range_str:<15} {action['name']:<10}\n"
            env_description += "=" * 80 + "\n\n"
        else:
            env_description += f"ACTION SPACE: {env_info['action_type']} ({env_info['action_dims']} dims)\n"
            env_description += f"  {env_info.get('action_info', 'See environment docs')}\n\n"
        
        # Add Observation Space details if available
        if 'observation_space_detail' in env_info:
            obs_detail = env_info['observation_space_detail']
            env_description += f"OBSERVATION SPACE: {obs_detail['type']}\n"
            env_description += "=" * 90 + "\n"
            env_description += f"{'Num':<5} {'Observation':<45} {'Name':<15} {'Type':<25}\n"
            env_description += "-" * 90 + "\n"
            for obs in obs_detail['observations']:
                env_description += f"{obs['num']:<5} {obs['observation']:<45} {obs['name']:<15} {obs['unit']:<25}\n"
            env_description += "=" * 90 + "\n\n"
        else:
            env_description += f"OBSERVATION SPACE: {env_info['obs_type']} ({env_info['obs_dims']} dims)\n"
            env_description += f"  {env_info.get('observation_info', 'See environment docs')}\n\n"
        
        # Add Reward Function if available
        if 'reward_function' in env_info:
            reward_info = env_info['reward_function']
            env_description += "REWARD FUNCTION:\n"
            env_description += f"  Formula: {reward_info.get('formula', 'Not specified')}\n"
            if 'forward_reward' in reward_info:
                env_description += f"  Forward Reward: {reward_info['forward_reward']}\n"
            if 'ctrl_cost' in reward_info:
                env_description += f"  Control Cost: {reward_info['ctrl_cost']}\n"
            env_description += f"  Goal: {reward_info.get('goal', 'Maximize reward')}\n\n"
        
        # Adapt prompt based on dual-video availability
        # ONLY show dual-video instructions if USE_DEMO_VIDEO is enabled AND reference exists
        if use_video and reference_video_path and config.USE_DEMO_VIDEO:
            prompt = (
                "You are improving a controller by learning from a reference demonstration.\n\n"
                "\n"
                "                    TWO VIDEOS PROVIDED\n"
                "\n\n"
                "1. REFERENCE VIDEO (First video):\n"
                "   - Shows a WELL-TRAINED AGENT successfully performing the task\n"
                "   - This is the TARGET BEHAVIOR you should replicate\n"
                "   - Study HOW it moves, WHEN it applies forces, and its overall strategy\n\n"
                "2. CURRENT POLICY VIDEO (Second video):\n"
                "   - Shows YOUR current controller's behavior\n"
                "   - This needs improvement to match the reference\n\n"
                "\n"
                "                    YOUR PRIMARY GOAL\n"
                "\n\n"
                "Make your controller behave AS CLOSELY AS POSSIBLE to the reference video.\n"
                "The reference demonstrates the CORRECT way to solve this task.\n\n"
                "ANALYSIS STEPS:\n"
                "1. Watch the REFERENCE video carefully:\n"
                "   - What movement patterns does it use?\n"
                "   - How does it coordinate its joints?\n"
                "   - What is the timing and rhythm of its actions?\n"
                "   - How does it maintain balance/stability?\n\n"
                "2. Watch YOUR CURRENT video:\n"
                "   - What is different from the reference?\n"
                "   - What mistakes is it making?\n"
                "   - What behaviors should be changed?\n\n"
                "3. Identify SPECIFIC CHANGES needed:\n"
                "   - Which parameters need adjustment?\n"
                "   - Which control strategies should be modified?\n"
                "   - How can you make it more like the reference?\n\n"
                "CRITICAL: Return ONLY valid Python code. No explanations, no markdown, no text.\n\n"
                f"{env_description}"
                f"{constraint_section}"
                "CURRENT CONTROLLER:\n"
                f"{current_code}\n\n"
                f"{problem_analysis_section}"
                f"{feedback_text}\n"
                "\n"
                "                         TASK\n"
                "\n\n"
                "Modify the controller to REPLICATE the reference video's behavior.\n\n"
                "Priority order:\n"
                "1. MATCH the reference's movement patterns (highest priority)\n"
                "2. REPLICATE the reference's coordination and timing\n"
                "3. ADOPT the reference's control strategy\n"
                "4. Meet all movement requirements if constraints are enabled\n"
                "5. Maintain or improve stability\n\n"
                "The reference video shows the SOLUTION. Your job is to make your\n"
                "controller behave the same way.\n\n"
                "CRITICAL: Return ONLY the complete improved Python code.\n"
                "No explanations, no markdown (no ```python), just pure Python code.\n"
            )
        else:
            prompt = (
                "You are improving a controller for a dynamic system.\n\n"
                "CRITICAL: Return ONLY valid Python code. No explanations, no markdown, no text.\n\n"
                f"{env_description}"
                f"{constraint_section}"
                "CURRENT CONTROLLER:\n"
                f"{current_code}\n\n"
                f"{problem_analysis_section}"
                f"{feedback_text}\n"
                "TASK:\n"
                "Improve this controller to achieve higher rewards while meeting all requirements. Consider:\n"
                "1. Better decision-making based on observations\n"
                "2. More sophisticated control strategies\n"
                "3. Handling edge cases\n"
                "4. Using problem-specific knowledge\n"
                "5. Address specific issues mentioned in feedback and analysis\n"
                "6. If images/video are provided, analyze them to understand actual behavior\n"
                "7. If constraints are enabled, prioritize meeting them over raw reward\n\n"
                "CRITICAL: Return ONLY the complete improved Python code.\n"
                "No explanations, no markdown (no ```python), just pure Python code.\n"
            )
        
        # [OK] FIX: Send video OR images based on what was prepared above
        # DUAL-VIDEO: Pass both reference_video_path and video_path
        if use_video:
            return self.generate(prompt, video_path=video_path,
                               reference_video_path=reference_video_path,  # NEW!
                               gen_num=gen_num, pop_num=pop_num, iteration=iteration,
                               prompt_type="improve_policy")
        elif use_images and keyframe_paths:
            return self.generate(prompt, image_paths=keyframe_paths,
                               gen_num=gen_num, pop_num=pop_num, iteration=iteration,
                               prompt_type="improve_policy")
        else:
            return self.generate(prompt, gen_num=gen_num, pop_num=pop_num, 
                               iteration=iteration, prompt_type="improve_policy")
    
    def fix_errors(self, code: str, error_msg: str, env_info: Dict,
              gen_num: int = 0, pop_num: int = 0, iteration: int = 0) -> str:
        """Fix errors in controller code"""
        
        # For Ollama, use direct method with validation
        if self.provider == 'ollama':
            print(f"    [LLM MANAGER] Using Ollama's fix_errors with validation")
            return self.client.fix_errors(code, error_msg, env_info, gen_num, pop_num, iteration)
        
        # For other providers, use generic method with autocorrections
        
        # FIX 1: Remove trailing % (common Claude Haiku bug)
        # This bug causes syntax errors: "return int(action)%"
        if code.rstrip().endswith('%'):
            code = code.rstrip('%').rstrip()
            print(f"    [AUTOCORRECT] Removed trailing '%' symbol (LLM bug)", flush=True)
            return code
        
        # FIX 2: Remove other trailing incomplete operators
        incomplete_operators = ['/', '*', '+', '-', '&', '|', '^']
        for op in incomplete_operators:
            if code.rstrip().endswith(op):
                code = code.rstrip(op).rstrip()
                print(f"    [AUTOCORRECT] Removed trailing '{op}' operator", flush=True)
                return code
        
        # FIX 3: Check for balanced parentheses
        open_count = code.count('(')
        close_count = code.count(')')
        if open_count != close_count:
            print(f"    [AUTOCORRECT] Unbalanced parentheses detected: {open_count} open, {close_count} close", flush=True)
            print(f"    [AUTOCORRECT] Asking LLM to fix...", flush=True)
            # Let LLM fix it with clear error message
        
        # FIX 4: Se erro "name 'np' is not defined", adiciona import
        if "'np' is not defined" in error_msg or "'numpy' is not defined" in error_msg:
            if "import numpy as np" not in code:
                code = "import numpy as np\n" + code
                print(f"    [AUTOCORRECT] Added missing numpy import", flush=True)
                return code
        
        prompt = (
            "Fix this Python code. The error was:\n"
            f"{error_msg}\n\n"
            "CURRENT CODE:\n"
            f"{code}\n\n"
            f"ENVIRONMENT: {env_info['name']}\n\n"
            "CRITICAL TEMPLATE REQUIREMENTS (MUST FOLLOW):\n"
            "1. Class name MUST be 'Policy' (not PolicyNet, Controller, Agent, etc.)\n"
            "2. Constructor MUST use PLURAL: __init__(self, state_dims, action_dims)\n"
            "3. MUST have __call__(self, state) method that returns action\n"
            "4. DO NOT use forward(), get_action(), compute_action() or evaluate() methods\n"
            "5. DO NOT inherit from nn.Module or any other class - use plain class Policy()\n"
            "6. Keep the fix minimal - only fix the error, don't restructure the code\n\n"
            "Return ONLY the fixed Python code. No explanations.\n"
        )
        
        return self.generate(prompt, gen_num=gen_num, pop_num=pop_num, 
                            iteration=iteration, prompt_type="fix_errors")
    
    def generate_variation(self, base_code: str, env_info: Dict,
                          gen_num: int = 0, pop_num: int = 0,
                          parent_reward: float = None) -> str:
        """
        Generate a SOFT variation of a controller (NOT drastic changes)
        
        Args:
            base_code: Base policy to vary from
            env_info: Environment information
            gen_num: Generation number
            pop_num: Population number
            parent_reward: Reward of the parent policy (for reference, not used directly)
            
        Returns:
            New varied policy code
        """
        # For Ollama, use direct method with validation
        if self.provider == 'ollama':
            print(f"[LLM MANAGER] Using Ollama's generate_variation with validation")
            return self.client.generate_variation(base_code, env_info, gen_num, pop_num)
        
        # For other providers, use generic method
        # Build rich environment description
        env_description = f"ENVIRONMENT: {env_info['name']}\n"
        env_description += f"DESCRIPTION: {env_info.get('description', 'No description available')}\n\n"
        
        # Add Action Space details if available
        if 'action_space_detail' in env_info:
            action_detail = env_info['action_space_detail']
            env_description += f"ACTION SPACE: {action_detail['type']}\n"
            env_description += "-" * 70 + "\n"
            for action in action_detail['actions']:
                env_description += f"  [{action['num']}] {action['action']:<45} ({action['name']})\n"
            env_description += "-" * 70 + "\n\n"
        else:
            env_description += f"ACTION SPACE: {env_info['action_type']} ({env_info['action_dims']} dims)\n\n"
        
        # Add Observation Space summary
        if 'observation_space_detail' in env_info:
            obs_detail = env_info['observation_space_detail']
            env_description += f"OBSERVATION SPACE: {obs_detail['type']}\n"
            env_description += "-" * 70 + "\n"
            env_description += f"You receive {len(obs_detail['observations'])} state variables:\n"
            # Show ALL observations (no limit)
            for obs in obs_detail['observations']:
                env_description += f"  [{obs['num']}] {obs['observation']:<45} ({obs['name']})\n"
            env_description += "-" * 70 + "\n\n"
        else:
            env_description += f"OBSERVATION SPACE: {env_info['obs_type']} ({env_info['obs_dims']} dims)\n\n"
        
        # Add Reward info
        if 'reward_function' in env_info:
            reward_info = env_info['reward_function']
            env_description += f"REWARD GOAL: {reward_info.get('goal', 'Maximize reward')}\n\n"
        
        prompt = (
            "Create a variation of this controller for evolutionary improvement.\n\n"
            "IMPORTANT: Make MODERATE changes, not drastic rewrites:\n"
            "- Adjust parameters and thresholds\n"
            "- Tweak control gains\n"
            "- Add or modify small conditional behaviors\n"
            "- Keep the overall structure similar\n\n"
            "CRITICAL: Return ONLY valid Python code. No explanations, no markdown.\n\n"
            f"{env_description}"
            "BASE CONTROLLER:\n"
            f"{base_code}\n\n"
            "TASK:\n"
            "Create a modified version that:\n"
            "1. Builds on the existing approach (don't completely change it)\n"
            "2. Adjusts parameters for potentially better performance\n"
            "3. May add small improvements or refinements\n"
            "4. Maintains code structure and style\n\n"
            "CRITICAL: Return ONLY the complete Python code for the modified controller.\n"
            "No explanations, no markdown (no ```python), just pure Python code.\n"
        )
        return self.generate(prompt, gen_num=gen_num, pop_num=pop_num, 
                           iteration=None, prompt_type="variation")
    
    def generate_aggressive_variation(self, base_code: str, env_info: Dict,
                                     gen_num: int = 0, pop_num: int = 0) -> str:
        """
        NEW: Generate an AGGRESSIVE variation of a controller (DRASTIC changes)
        
        Args:
            base_code: Base policy to vary from
            env_info: Environment information
            gen_num: Generation number
            pop_num: Population number
            
        Returns:
            New aggressively varied policy code
        """
        # For Ollama, use direct method with validation
        if self.provider == 'ollama':
            print(f"[LLM MANAGER] Using Ollama's generate_aggressive_variation with validation")
            return self.client.generate_aggressive_variation(base_code, env_info, gen_num, pop_num)
        
        # For other providers, use generic method
        # Build rich environment description
        env_description = f"ENVIRONMENT: {env_info['name']}\n"
        env_description += f"DESCRIPTION: {env_info.get('description', 'No description available')}\n\n"
        
        # Add Action Space details if available
        if 'action_space_detail' in env_info:
            action_detail = env_info['action_space_detail']
            env_description += f"ACTION SPACE: {action_detail['type']}\n"
            env_description += "-" * 70 + "\n"
            for action in action_detail['actions']:
                env_description += f"  [{action['num']}] {action['action']:<45} ({action['name']})\n"
            env_description += "-" * 70 + "\n\n"
        else:
            env_description += f"ACTION SPACE: {env_info['action_type']} ({env_info['action_dims']} dims)\n\n"
        
        # Add Observation Space summary
        if 'observation_space_detail' in env_info:
            obs_detail = env_info['observation_space_detail']
            env_description += f"OBSERVATION SPACE: {obs_detail['type']}\n"
            env_description += "-" * 70 + "\n"
            env_description += f"You receive {len(obs_detail['observations'])} state variables:\n"
            # Show ALL observations (no limit)
            for obs in obs_detail['observations']:
                env_description += f"  [{obs['num']}] {obs['observation']:<45} ({obs['name']})\n"
            env_description += "-" * 70 + "\n\n"
        else:
            env_description += f"OBSERVATION SPACE: {env_info['obs_type']} ({env_info['obs_dims']} dims)\n\n"
        
        # Add Reward info
        if 'reward_function' in env_info:
            reward_info = env_info['reward_function']
            env_description += f"REWARD GOAL: {reward_info.get('goal', 'Maximize reward')}\n"
            if 'formula' in reward_info:
                env_description += f"REWARD FORMULA: {reward_info['formula']}\n"
            env_description += "\n"
        
        prompt = (
            "Create a BOLD, EXPERIMENTAL variation of this controller.\n\n"
            "IMPORTANT: Make SIGNIFICANT changes to explore new approaches:\n"
            "- Try completely different control strategies\n"
            "- Experiment with alternative algorithms\n"
            "- Add complex behaviors or state machines\n"
            "- Test unconventional ideas\n"
            "- Don't be afraid to restructure significantly\n\n"
            "CRITICAL: Return ONLY valid Python code. No explanations, no markdown.\n\n"
            f"{env_description}"
            "BASE CONTROLLER:\n"
            f"{base_code}\n\n"
            "TASK:\n"
            "Create a radically different version that:\n"
            "1. Explores new control paradigms (PID, neural networks, state machines, etc.)\n"
            "2. Tests creative solutions\n"
            "3. May use completely different parameters or logic\n"
            "4. Takes risks to discover better approaches\n\n"
            "EXAMPLES OF BOLD CHANGES:\n"
            "- Switch from PID to state machine\n"
            "- Add predictive models\n"
            "- Implement adaptive control\n"
            "- Use completely different thresholds\n\n"
            "CRITICAL: Return ONLY the complete Python code for the experimental controller.\n"
            "No explanations, no markdown (no ```python), just pure Python code.\n"
        )
        return self.generate(prompt, gen_num=gen_num, pop_num=pop_num, 
                           iteration=None, prompt_type="aggressive_variation")
    
    def analyze_video(self, video_path: str, env_info: Dict,
                     gen_num: int = 0, pop_num: int = 0, iteration: int = 0,
                     is_reference: bool = False) -> str:
        """
        NEW: Let LLM analyze video and describe what it sees
        
        Args:
            video_path: Path to video file
            env_info: Environment information
            gen_num: Generation number
            pop_num: Population number
            iteration: Iteration number
            is_reference: If True, this is a reference demo (well-trained agent)
            
        Returns:
            Text description of video by LLM
        """
        if not self._supports_video():
            return "Video analysis not supported by this model."
        
        if is_reference:
            num_frames = getattr(config, 'NUM_FRAMES_PER_VIDEO', 20)
            prompt = (
                f"Analyze this video showing a WELL-TRAINED agent performing '{env_info['name']}'.\n\n"
                f"You are viewing {num_frames} frames uniformly sampled from the demonstration video.\n"
                f"TASK: {env_info['description']}\n\n"
                "Provide a detailed analysis (under 250 words) covering:\n\n"
                "1. VISUAL OBSERVATIONS:\n"
                "   - Describe the agent's physical state across the frames (position, orientation, configuration)\n"
                "   - Note any changes in velocity, acceleration, or momentum visible between frames\n"
                "   - Identify key visual patterns or trajectories in the movement\n\n"
                "2. STRATEGY & APPROACH:\n"
                "   - What high-level strategy does the agent employ to accomplish the task?\n"
                "   - How does the strategy evolve across the sequence of frames?\n"
                "   - What makes this approach effective?\n\n"
                "3. MOVEMENT SEQUENCE:\n"
                "   - Describe the temporal sequence of actions (beginning -> middle -> end)\n"
                "   - Note any critical transitions or key moments visible in the frames\n"
                "   - Identify repetitive patterns or one-time maneuvers\n\n"
                "4. CONTROL CHARACTERISTICS:\n"
                "   - Assess control quality: smooth, jerky, reactive, planned, adaptive\n"
                "   - Describe how the agent responds to environmental constraints\n"
                "   - Note precision, stability, and consistency across frames\n\n"
                "5. SUCCESS FACTORS:\n"
                "   - What specific behaviors or control patterns enable task completion?\n"
                "   - Which aspects of the demonstration are most critical to replicate?\n\n"
                "Be highly specific and observational. Reference concrete visual evidence from the frames. "
                "Focus on measurable behaviors and physical observations rather than abstract assumptions.\n\n"
                "Format:\n"
                "VISUAL: [2-3 sentences]\n"
                "STRATEGY: [2-3 sentences]\n"
                "MOVEMENTS: [2-3 sentences]\n"
                "CONTROL: [2-3 sentences]\n"
                "SUCCESS: [2-3 sentences]\n"
            )
        else:
            num_frames = getattr(config, 'NUM_FRAMES_PER_VIDEO', 20)
            prompt = (
                f"Analyze this video of an agent attempting '{env_info['name']}'.\n\n"
                f"You are viewing {num_frames} frames uniformly sampled from the agent's behavior video.\n"
                f"TASK: {env_info['description']}\n\n"
                "Provide a detailed analysis (under 250 words) covering:\n\n"
                "1. VISUAL OBSERVATIONS:\n"
                "   - Describe the agent's physical state and configuration across frames\n"
                "   - Note positions, orientations, velocities visible in the sequence\n"
                "   - Identify unusual movements, oscillations, or instabilities\n\n"
                "2. BEHAVIOR SEQUENCE:\n"
                "   - What actions does the agent take? Describe the temporal progression\n"
                "   - How does behavior evolve from beginning to end of the episode?\n"
                "   - Are there repeated patterns or random exploration?\n\n"
                "3. STRENGTHS:\n"
                "   - What aspects of the behavior work well or show promise?\n"
                "   - Which movements or strategies are partially successful?\n"
                "   - What positive behaviors should be preserved?\n\n"
                "4. PROBLEMS & INEFFICIENCIES:\n"
                "   - What failures, errors, or suboptimal behaviors are visible?\n"
                "   - Describe any oscillations, instabilities, or divergent behavior\n"
                "   - What prevents the agent from achieving the task goal?\n"
                "   - Are there violations of physical constraints or inefficient movements?\n\n"
                "5. SPECIFIC IMPROVEMENTS:\n"
                "   - Suggest 3-4 concrete, actionable changes to the control policy\n"
                "   - Reference specific visual evidence from the frames\n"
                "   - Prioritize changes that address the most critical problems\n\n"
                "Be highly observational and specific. Use concrete descriptions based on visual evidence. "
                "Avoid vague statements - every observation should reference something visible in the frames.\n\n"
                "Format:\n"
                "VISUAL: [2-3 sentences]\n"
                "BEHAVIOR: [2-3 sentences]\n"
                "STRENGTHS: [2 sentences]\n"
                "PROBLEMS: [2-3 sentences]\n"
                "SUGGESTIONS: [3-4 concrete improvements]\n"
            )
        
        try:
            # Generate with video
            response_text = self.generate(
                prompt, 
                video_path=video_path,
                gen_num=gen_num, 
                pop_num=pop_num, 
                iteration=iteration,
                prompt_type="analyze_video"
            )
            
            # Save LLM description if configured
            if config.SAVE_LLM_VIDEO_DESCRIPTIONS:
                # [OK] GARANTIR que o diretrio existe
                os.makedirs(config.PROMPTS_DIR, exist_ok=True)
                
                timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                desc_file = os.path.join(
                    config.PROMPTS_DIR,
                    f"{timestamp}_gen{gen_num}_pop{pop_num}_iter{iteration}_video_description.txt"
                )
                
                # [OK] ADICIONAR mensagem de debug
                print(f"    [SAVE] Saving video description to: {desc_file}")
                
                with open(desc_file, 'w', encoding='utf-8') as f:
                    f.write(f"VIDEO: {video_path}\n")
                    f.write("=" * 80 + "\n\n")
                    f.write(response_text)
                
                # [OK] CONFIRMAR que foi salvo
                if os.path.exists(desc_file):
                    print(f"    [OK] Video description saved successfully!")
                else:
                    print(f"    [ERROR] Failed to save video description!")
            
            return response_text
        except Exception as e:
            error_msg = f"Error analyzing video: {str(e)}"
            print(f"    [ERROR] {error_msg}")
            return error_msg
