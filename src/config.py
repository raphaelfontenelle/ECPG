import os
"""
Global Configuration Settings - MULTI-ENVIRONMENT DUAL-VIDEO SUPPORT
OPTIMIZED VERSION: More permissive constraints for better exploration
ECONOMIA VERSION: Sistema hibrido Gemini+Haiku e video analysis otimizado
"""

# Evolution Parameters
NUM_GENERATIONS = 20
POPULATION_SIZE = 18
EPISODES_PER_EVAL = 21
# Number of evaluation episodes per policy to compute robust performance metrics
# Each policy is rolled out N times with different random seeds
# Final score uses MEDIAN (not mean) to reduce sensitivity to outliers
# Odd number ensures clean median value (e.g., 21 episodes -> 11th sorted value)
# Trade-off: Higher N = more robust but slower evaluation

NO_IMPROVEMENT_THRESHOLD = 3
# Maximum number of consecutive iterations without improvement before stopping refinement
# Prevents wasting time on policies that have plateaued
# Higher values = more patient (tries harder to improve)
# Lower values = gives up faster (more exploration, less exploitation)

MAX_ITERATIONS_PER_POPULATION = 2
# Absolute maximum number of refinement iterations per policy
# Prevents infinite improvement loops and controls experiment duration
# Acts as a hard ceiling - stops even if policy is still improving
# For ablation study: set HIGH (e.g., 10) to test maximum refinement capability

# Parallelization
USE_PARALLEL = True
MAX_WORKERS = 2

# Elitism Configuration
ELITISM_ENABLED = True
ELITISM_COUNT = 2

# Aggressive Mutation Slots
AGGRESSIVE_MUTATION_ENABLED = True
AGGRESSIVE_MUTATION_COUNT = 2

# Selection Weight Exponent
SELECTION_WEIGHT_EXPONENT = 1.5

# Error Handling Configuration
ENABLE_CODE_FIX = True
MAX_ERROR_FIX_RETRIES = 5
NO_PROGRESS_THRESHOLD = 2

# Metrics Display Configuration
PURE_METRICS_ONLY = True  # Set to True to show only pure numbers without interpretative comments
                           # For academic rigor: eliminates human interference in evolutionary process

# Checkpoint Configuration
CHECKPOINT_SAVE_INTERVAL = 60  # Save checkpoint every 60 seconds (1 minute)
CHECKPOINT_SAVE_EVERY_GENERATION = True  # Force save at end of each generation
CHECKPOINT_CLEAR_ON_SUCCESS = False  # Keep checkpoints after successful completion (for debugging)

# Best Policies Recording (for reports)
RECORD_BEST_POLICIES = True  # Re-record top policies with video for report
NUM_BEST_POLICIES_TO_RECORD = 3  # Number of top policies to re-record

# ==========================================
# SISTEMA HIBRIDO LLM - ECONOMIA
# ==========================================
# Escolha um dos presets abaixo descomentando:

# PRESET 1: Gemini (video) + Claude Haiku (code) - CUSTO: ~$0.52/experimento
# USE_HYBRID_LLM_SYSTEM = True
# VIDEO_ANALYSIS_LLM_PROVIDER = 'gemini'
# VIDEO_ANALYSIS_LLM_MODEL = 'flash'
# CODE_GENERATION_LLM_PROVIDER = 'claude'
# CODE_GENERATION_LLM_MODEL = 'haiku'

# PRESET 2: Qwen3-VL LOCAL (video) + Claude Haiku (code) - CUSTO: ~$0.26/experimento iA? RECOMENDADO
USE_HYBRID_LLM_SYSTEM = True
VIDEO_ANALYSIS_LLM_PROVIDER = 'ollama'
VIDEO_ANALYSIS_LLM_MODEL = 'qwen3-vl:8b'          # 8B para analise de video (leve, rapido)
CODE_GENERATION_LLM_PROVIDER = 'ollama'
CODE_GENERATION_LLM_MODEL = 'qwen3-coder:30b'     # 30B especializado em codigo (melhor qualidade)

# PRESET 3: 100% Qwen3-VL LOCAL (video + code) - CUSTO: R$ 0.00 (FREE!)
# USE_HYBRID_LLM_SYSTEM = True
# VIDEO_ANALYSIS_LLM_PROVIDER = 'qwen3-vl'
# VIDEO_ANALYSIS_LLM_MODEL = 'base'
# CODE_GENERATION_LLM_PROVIDER = 'qwen3-vl'  # Tambem usar Qwen3-VL para codigo!
# CODE_GENERATION_LLM_MODEL = 'base'

# PRESET 4: Somente Claude Haiku (sem hibrido) - CUSTO: ~$0.30/experimento
# USE_HYBRID_LLM_SYSTEM = False
# # Quando False, usa as configs abaixo (ignoradas se True)
# LLM_PROVIDER = 'claude'
# LLM_MODEL = 'haiku'

# ==========================================
# VIDEO ANALYSIS MODE - ECONOMY
# ==========================================
# Controls WHEN to analyze video during policy improvement iterations
# Options:
#   "all" - Analyzes video in ALL iterations (default behavior, more expensive)
#   "last_only" - Analyzes video ONLY in the last iteration (67% savings!)
#   "median" - Records video from the MEDIAN reward episode (most representative behavior)
#   "every_n" - Analyzes every N iterations (configurable via VIDEO_ANALYSIS_EVERY_N)
VIDEO_ANALYSIS_MODE = 'median'
VIDEO_ANALYSIS_EVERY_N = 2  # Used only if VIDEO_ANALYSIS_MODE = "every_n"

# IMPORTANT: Videos are still RECORDED in all iterations for visual record
# Only the LLM ANALYSIS (which costs $0.04) is controlled by the mode above

# ==========================================
# VIDEO FRAME EXTRACTION - CONFIGURAVEL
# ==========================================
# Numero de frames a extrair de cada video para analise
# Valores recomendados:
#   10 frames - Rapido, analise basica (~3-5s por video)
#   15 frames - Balanceado (~4-6s por video)
#   20 frames - Detalhado, analise profunda (~5-8s por video) - RECOMENDADO PELO ORIENTADOR
#   30 frames - Muito detalhado (~8-12s por video)
# 
# Trade-off: Mais frames = analises mais detalhadas mas tempo de processamento maior
# Com modelo local (Qwen3-VL): custo zero, apenas tempo de GPU
# Com API (Gemini/Claude): custo proporcional ao numero de frames
NUM_FRAMES_PER_VIDEO = 10  # Default: 20 frames conforme solicitado pelo orientador

# LLM Settings
AVAILABLE_LLMS = {
    'claude': {
        'name': 'Claude (Anthropic)',
        'models': {
            'sonnet': {
                'name': 'Claude Sonnet 4.5',
                'model_id': 'claude-sonnet-4-5-20250929',
                'description': 'Most intelligent model, best for complex reasoning'
            },
            'opus': {
                'name': 'Claude Opus 4.1',
                'model_id': 'claude-opus-4-1-20250805',
                'description': 'Extremely capable, slower but highest quality'
            },
            'haiku': {
                'name': 'Claude Haiku 4.5',
                'model_id': 'claude-haiku-4-5-20251001',
                'description': 'Fast and cost-effective, great for code generation'
            }
        }
    },
    'openai': {
        'name': 'OpenAI',
        'models': {
            'gpt4': {
                'name': 'GPT-4 Turbo',
                'model_id': 'gpt-4-turbo-preview',
                'description': 'Most capable GPT-4 model'
            },
            'gpt4o': {
                'name': 'GPT-4o',
                'model_id': 'gpt-4o',
                'description': 'Optimized for speed and cost'
            },
            'gpt4o-mini': {
                'name': 'GPT-4o Mini',
                'model_id': 'gpt-4o-mini',
                'description': 'Fast and cost-effective'
            }
        }
    },
    'gemini': {
        'name': 'Google Gemini',
        'models': {
            'pro': {
                'name': 'Gemini 2.5 Pro',
                'model_id': 'gemini-2.5-pro',
                'description': 'Most capable Gemini model'
            },
            'flash': {
                'name': 'Gemini 2.5 Flash',
                'model_id': 'gemini-2.5-flash',
                'description': 'Fast and efficient, native video support'
            },
            'flash-lite': {
                'name': 'Gemini 2.5 Flash Lite',
                'model_id': 'gemini-2.5-flash-lite',
                'description': 'Fastest and most cost-effective'
            }
        }
    },
    'ollama': {
        'name': 'Ollama (Local)',
        'models': {
            'qwen3-vl:8b': {
                'name': 'Qwen3-VL 8B',
                'model_id': 'qwen3-vl:8b',
                'description': 'Local vision-language model, FREE (no API costs)'
            },
            'qwen3-coder:30b': {
                'name': 'Qwen3-Coder 30B',
                'model_id': 'qwen3-coder:30b',
                'description': 'Local code generation model, specialized for programming'
            }
        }
    },
    'qwen3-vl': {
        'name': 'Qwen3-VL (Local)',
        'models': {
            'base': {
                'name': 'Qwen3-VL 8B',
                'model_id': 'qwen3-vl-8b',
                'description': 'Local vision-language model, FREE (no API costs)',
                'model_path': os.getenv('QWEN3_VL_PATH', './models/qwen3-vl-8b')
            }
        }
    }
}

# API Keys Environment Variable Names
API_KEY_NAMES = {
    'claude': 'ANTHROPIC_API_KEY',
    'openai': 'OPENAI_API_KEY',
    'gemini': 'GEMINI_API_KEY',
    'ollama': None  # Local server, no API key needed
}

# Execution Settings
EXECUTION_TIMEOUT = 300
LLM_API_TIMEOUT = 300 # 5 minutes timeout for API calls

# Video Analysis by LLM
VIDEO_ANALYSIS_BY_LLM = True
SEND_FULL_VIDEO = True
SAVE_LLM_VIDEO_DESCRIPTIONS = True

# Video Configuration
VIDEO_WIDTH = 480      
VIDEO_HEIGHT = 360
VIDEO_FPS = 12        
VIDEO_FRAME_SKIP = 4   

# Logging
LOG_DIR = 'outputs/logs'
REPORT_DIR = 'outputs/reports'
POLICY_DIR = 'outputs/policies'
VIDEO_DIR = 'outputs/videos'

# Debug Settings
SAVE_PROMPTS_AND_FEEDBACK = True
PROMPTS_DIR = 'outputs/prompts'

# Metrics Display
SHOW_DETAILED_METRICS = True

# Visualization
FIGURE_DPI = 300
FIGURE_SIZE = (12, 8)
HEATMAP_CMAP = 'viridis'


# ==========================================
# DUAL-VIDEO MULTI-ENVIRONMENT SUPPORT
# ==========================================

# Flag global - habilitar dual-video
USE_DEMO_VIDEO = True

# Dicionario de videos de demonstracao por ambiente
DEMO_VIDEO_PATHS = {
    'HalfCheetah-v5': './demos/HalfCheetah-v5_demo.mp4',
    'Ant-v5': './demos/reference_ant.mp4',
    'Humanoid-v5': './demos/reference_humanoid.mp4',
    'Walker2d-v5': './demos/reference_walker2d.mp4',
    'Swimmer-v5': './demos/reference_swimmer.mp4',
    'Hopper-v3': './demos/reference_hopper.mp4',
    'Reacher-v5': './demos/Reacher-v5_demo.mp4',
    'LunarLander-v3': './demos/LunarLander-v3_demo.mp4',
}

# Fallback para video generico
DEMO_VIDEO_FALLBACK = './demos/reference_generic.mp4'

# Funcao helper para obter video de demonstracao do ambiente
def get_demo_video_path(env_name):
    """
    Retorna o caminho do video de demonstracao para o ambiente especificado
    
    Args:
        env_name: Nome do ambiente (e.g., 'HalfCheetah-v5')
        
    Returns:
        Caminho do video de demonstracao
    """
    return DEMO_VIDEO_PATHS.get(env_name, DEMO_VIDEO_FALLBACK)


# ==========================================
# POLICY QUALITY CONSTRAINTS - OPTIMIZED
# ==========================================

# System enabled with warm-up period
ENABLE_POLICY_QUALITY_CONSTRAINTS = False

# aoe? OPTIMIZED: Allow 2 generations of free exploration before applying constraints
CONSTRAINT_WARMUP_GENERATIONS = 2  # Changed from 0 to 2

# aoe? OPTIMIZED: More permissive configurations for all environments
CONSTRAINT_CONFIGS = {
    'HalfCheetah-v5': {
        'check_height': True,
        'min_height': 0.03,              #  Reduced from 0.05 - more permissive
        'check_symmetry': True,
        'min_symmetry': 0.5,             #  Reduced from 0.6 - more permissive
        'check_joint_activity': True,
        'max_inactive_joints': 5,        #  Increased from 4 - allows more inactive
        'min_joint_activity': 0.10,      #  Reduced from 0.12 - less strict
        'check_forward_progress': True,
        'min_net_distance': 2.0,         #  Reduced from 3.0 - easier to satisfy
        'min_forward_fraction': 0.6      #  Reduced from 0.7 - more permissive
    },
    'Ant-v5': {
        'check_height': True,
        'min_height': 0.15,              #  Reduced from 0.2 - more permissive
        'check_symmetry': True,
        'min_symmetry': 0.6,             #  Reduced from 0.7 - more permissive
        'check_joint_activity': True,
        'max_inactive_joints': 3,        #  Increased from 2 - allows more inactive
        'min_joint_activity': 0.12       #  Reduced from 0.15 - less strict
    },
    'Swimmer-v5': {
        'check_height': False,           # N/A for Swimmer
        'check_symmetry': False,         # N/A for Swimmer
        'check_joint_activity': True,
        'max_inactive_joints': 2,        #  Increased from 1 - more permissive
        'min_joint_activity': 0.15       #  Reduced from 0.20 - less strict
    },
    'Humanoid-v5': {
        'check_height': True,
        'min_height': 0.6,               # Reduced from 0.8 - more permissive
        'check_symmetry': True,
        'min_symmetry': 0.65,            #  Reduced from 0.75 - more permissive
        'check_joint_activity': True,
        'max_inactive_joints': 6,        #  Increased from 4 - allows more inactive
        'min_joint_activity': 0.10       #  Reduced from 0.12 - less strict
    },
    'Hopper-v3': {
        'check_height': True,
        'min_height': 0.2,               #  Reduced from 0.3 - more permissive
        'check_symmetry': False,         # N/A for single-leg robot
        'check_joint_activity': True,
        'max_inactive_joints': 2,        #  Increased from 1 - more permissive
        'min_joint_activity': 0.12       #  Reduced from 0.15 - less strict
    },
    'Walker2d-v5': {
        'check_height': True,
        'min_height': 0.4,               #  Reduced from 0.5 - more permissive
        'check_symmetry': True,
        'min_symmetry': 0.6,             #  Reduced from 0.7 - more permissive
        'check_joint_activity': True,
        'max_inactive_joints': 3,        #  Increased from 2 - allows more inactive
        'min_joint_activity': 0.12       #  Reduced from 0.15 - less strict
    },
    'Reacher-v5': {
        'check_height': False,           # N/A for Reacher (fixed arm, not locomotion)
        'check_symmetry': False,         # N/A for Reacher (serial manipulator)
        'check_joint_activity': True,
        'max_inactive_joints': 0,        # Both joints should be active to reach target
        'min_joint_activity': 0.15       # Joints must move to reach random target
    }
}

# Configuracao padrao para ambientes nao especificados
DEFAULT_CONSTRAINT_CONFIG = {
    'check_height': False,
    'check_symmetry': False,
    'check_joint_activity': True,
    'max_inactive_joints': 999,
    'min_joint_activity': 0.05
}
