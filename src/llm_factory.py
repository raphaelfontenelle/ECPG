"""
LLM Manager Factory - Sistema Hibrido + LOCAL
Cria managers apropriados baseado na configuracao

USO:
- Gemini Flash: Para analise de video (barato, suporte nativo a video)
- Claude Haiku: Para geracao e melhoria de codigo (5x mais barato, excelente para codigo)
- LOCAL: QWEN3-VL ou LLaVA + QWEN3-VL (custo ZERO!)
"""

import config
from llm_manager import LLMManager
from local_llm_wrapper import LocalLLMWrapper


class LLMManagerFactory:
    """Factory para criar LLM managers com sistema hibrido"""
    
    @staticmethod
    def create_video_analysis_manager():
        """
        Cria manager para analise de video
        Usa Gemini Flash por padrao (suporte nativo a video, barato)
        """
        if config.USE_HYBRID_LLM_SYSTEM:
            provider = config.VIDEO_ANALYSIS_LLM_PROVIDER
            model = config.VIDEO_ANALYSIS_LLM_MODEL
        else:
            # Fallback: usar o primeiro LLM disponivel com suporte a video
            provider = 'gemini'
            model = 'flash'
        
        return LLMManager(provider, model)
    
    @staticmethod
    def create_code_generation_manager():
        """
        Cria manager para geracao/melhoria de codigo
        Usa Claude Haiku por padrao (excelente para codigo, 5x mais barato que Gemini)
        """
        if config.USE_HYBRID_LLM_SYSTEM:
            provider = config.CODE_GENERATION_LLM_PROVIDER
            model = config.CODE_GENERATION_LLM_MODEL
        else:
            # Fallback: usar o primeiro LLM disponivel
            provider = 'claude'
            model = 'haiku'
        
        return LLMManager(provider, model)
    
    @staticmethod
    def create_unified_manager():
        """
        Cria um unico manager que usa o mesmo LLM para tudo
        Util para comparacao ou quando o sistema hibrido esta desabilitado
        """
        # Usar o manager de codigo (geralmente o mais usado)
        return LLMManagerFactory.create_code_generation_manager()


class HybridLLMWrapper:
    """
    Wrapper que expoe a mesma interface do LLMManager
    mas usa diferentes LLMs para diferentes tarefas
    
    USO:
        llm = HybridLLMWrapper()
        llm.analyze_video(...)  # Usa Gemini Flash
        llm.generate_initial_policy(...)  # Usa Claude Haiku
        llm.improve_policy(...)  # Usa Claude Haiku
    """
    
    def __init__(self):
        """Inicializa managers para video e codigo"""
        self.video_manager = LLMManagerFactory.create_video_analysis_manager()
        self.code_manager = LLMManagerFactory.create_code_generation_manager()
        
        # Print info sobre configuracao
        print(f"[HYBRID LLM] Video Analysis: {self.video_manager.provider} / {self.video_manager.model_key}")
        print(f"[HYBRID LLM] Code Generation: {self.code_manager.provider} / {self.code_manager.model_key}")
    
    def analyze_video(self, *args, **kwargs):
        """Analisa video usando Gemini"""
        return self.video_manager.analyze_video(*args, **kwargs)
    
    def generate_initial_policy(self, *args, **kwargs):
        """Gera politica inicial usando Claude Haiku"""
        return self.code_manager.generate_initial_policy(*args, **kwargs)
    
    def improve_policy(self, *args, **kwargs):
        """Melhora politica usando Claude Haiku"""
        return self.code_manager.improve_policy(*args, **kwargs)
    
    def fix_errors(self, *args, **kwargs):
        """Corrige erros usando Claude Haiku"""
        return self.code_manager.fix_errors(*args, **kwargs)
    
    def generate_variation(self, *args, **kwargs):
        """Gera variacao usando Claude Haiku"""
        return self.code_manager.generate_variation(*args, **kwargs)
    
    def generate_aggressive_variation(self, *args, **kwargs):
        """Gera variacao agressiva usando Claude Haiku"""
        return self.code_manager.generate_aggressive_variation(*args, **kwargs)


def create_llm_manager():
    """
    Helper function para criar o manager apropriado
    
    Returns:
        LLMManager ou HybridLLMWrapper dependendo da configuracao
    """
    if config.USE_HYBRID_LLM_SYSTEM:
        return HybridLLMWrapper()
    else:
        return LLMManagerFactory.create_unified_manager()


def create_local_llm(mode="qwen_pure", prompts_dir="prompts"):
    """
    Cria LLM local (QWEN ou Hibrido)
    
    Args:
        mode: "qwen_pure" ou "hybrid"
        prompts_dir: Diretorio para salvar prompts
        
    Returns:
        LocalLLMWrapper instance
    """
    print(f"\n[LOCAL LLM] Creating local LLM with mode: {mode}")
    
    return LocalLLMWrapper(
        mode=mode,
        qwen_model_path="Qwen/Qwen3-VL-8B-Instruct",
        llava_model_path="D:/models/llava-next-video-7b",
        prompts_dir=prompts_dir
    )
