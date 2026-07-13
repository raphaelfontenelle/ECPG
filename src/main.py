#!/usr/bin/env python3
"""
Main Script - ECPG Evolution System
COM MENUS INTERATIVOS COMPLETOS (LLM + AMBIENTE + LOCAL)
"""

import argparse
import datetime
import os
import sys
from pathlib import Path

# Imports do sistema
from llm_manager import LLMManager
from llm_factory import HybridLLMWrapper, create_llm_manager, create_local_llm
from evolution import EvolutionEngine
from env_scraper import EnvironmentScraper
from logger import EvolutionLogger
from checkpoint_manager import CheckpointManager, prompt_user_for_recovery
from reporter import ReportGenerator
from report_generator import HTMLReportGenerator
from best_policy_recorder import BestPolicyRecorder
import config


def select_environment():
    """
    Menu interativo para selecionar ambiente
    """
    print("\n" + "="*80)
    print("SELECT ENVIRONMENT")
    print("="*80)
    
    # Lista de ambientes organizados por categoria com dificuldade
    environments = {
        'MuJoCo Locomotion': [
            ('HalfCheetah-v5', 'Fast quadruped robot', 'Medium'),
            ('Ant-v5', 'Four-legged robot', 'Hard'),
            ('Humanoid-v5', 'Bipedal humanoid', 'Very Hard'),
            ('Walker2d-v5', 'Two-legged walker', 'Medium'),
            ('Hopper-v3', 'One-legged hopper', 'Medium'),
            ('Swimmer-v5', 'Swimming robot', 'Easy')
        ],
        'MuJoCo Manipulation': [
            ('Reacher-v5', 'Reach target with arm', 'Easy'),
            ('Pusher-v5', 'Push object to target', 'Medium'),
        ],
        'Classic Control': [
            ('CartPole-v1', 'Balance pole on cart', 'Easy'),
            ('MountainCar-v0', 'Drive car up hill', 'Hard'),
            ('Pendulum-v1', 'Swing pendulum upright', 'Easy'),
            ('Acrobot-v1', 'Swing acrobot to goal', 'Medium')
        ],
        'Box2D': [
            ('LunarLander-v3', 'Land spacecraft', 'Medium'),
            ('BipedalWalker-v3', 'Bipedal walking', 'Hard'),
            ('CarRacing-v2', 'Race car on track', 'Hard')
        ]
    }
    
    # Montar menu
    idx = 1
    env_list = []
    
    for category, envs in environments.items():
        print(f"\n{category}:")
        for env_name, description, difficulty in envs:
            # Colorir dificuldade (simbolos)
            if difficulty == 'Easy':
                diff_symbol = '[*  ]'
            elif difficulty == 'Medium':
                diff_symbol = '[** ]'
            elif difficulty == 'Hard':
                diff_symbol = '[***]'
            else:  # Very Hard
                diff_symbol = '[****]'
            
            print(f"  {idx}. {env_name:<25} {diff_symbol} {description}")
            env_list.append(env_name)
            idx += 1
    
    print("\n" + "="*80)
    print("Difficulty: [*  ] Easy  [** ] Medium  [***] Hard  [****] Very Hard")
    print("="*80)
    
    while True:
        try:
            choice = input(f"Select environment (1-{len(env_list)}): ").strip()
            
            choice_num = int(choice)
            if 1 <= choice_num <= len(env_list):
                selected = env_list[choice_num - 1]
                print(f"\n[SELECTED] Environment: {selected}")
                return selected
            else:
                print(f"Invalid choice. Please select 1-{len(env_list)}.")
        except ValueError:
            print(f"Invalid input. Please enter a number between 1-{len(env_list)}.")
        except KeyboardInterrupt:
            print("\n\nExiting...")
            sys.exit(0)


def select_llm_interactive(prompts_dir="prompts"):
    """
    print(f"\n[DEBUG] select_llm_interactive called with prompts_dir='{prompts_dir}'")\n    print(f"[DEBUG] Absolute: '{os.path.abspath(prompts_dir)}'")\n    \n    Menu interativo para selecionar LLM
    ATUALIZADO: Agora inclui op locais (custo ZERO)
    """
    print("\n" + "="*80)
    print("SELECT LLM PROVIDER")
    print("="*80)
    
    print("\nCloud APIs (Requires API Keys):")
    print("  1. Claude Haiku           (Fast, economical)")
    print("  2. Gemini Flash           (Video support, cheap)")
    print("  3. GPT-4o-mini            (Fast, cheap)")
    print("  4. Hybrid (Gemini + Haiku) (Cost-optimized: ~$0.52/experiment)")
    
    print("\nHybrid (Local + Cloud):")
    print("  7. Qwen3-VL + Haiku       (Local video, Cloud code: ~$0.26/experiment)")
    
    print("\nLocal Models (Zero Cost, Requires GPU):")
    print(f"  5. QWEN3-VL Pure          ({config.NUM_FRAMES_PER_VIDEO} frames + code, ~14GB VRAM)")
    print("  6. LLaVA + QWEN3-VL       (Native video + code, ~20GB VRAM)")
    
    print("\n" + "="*80)
    
    while True:
        try:
            choice = input("Select LLM (1-7): ").strip()
            
            if choice == '1':
                return LLMManager('claude', 'haiku')
            elif choice == '2':
                return LLMManager('gemini', 'flash')
            elif choice == '3':
                return LLMManager('openai', 'gpt4omini')
            elif choice == '4':
                print("\n[HYBRID] Using Gemini Flash (video) + Claude Haiku (code)")
                return HybridLLMWrapper()
            elif choice == '7':
                print("\n[HYBRID LOCAL+CLOUD] Using Qwen3-VL (local video) + Claude Haiku (code)")
                print("  - Video analysis: Qwen3-VL LOCAL (R$ 0.00)")
                print("  - Code generation: Claude Haiku API (~$0.26/experiment)")
                print("  - Total cost: ~50% vs full cloud!")
                # Temporariamente ajustar config para usar Qwen3-VL no video
                original_video_provider = config.VIDEO_ANALYSIS_LLM_PROVIDER
                original_video_model = config.VIDEO_ANALYSIS_LLM_MODEL
                config.VIDEO_ANALYSIS_LLM_PROVIDER = 'qwen3-vl'
                config.VIDEO_ANALYSIS_LLM_MODEL = 'base'
                return HybridLLMWrapper()
            elif choice == '5':
                print("\n[LOCAL] Loading QWEN3-VL Pure (this may take 30-60s)...")
                print(f"  - Video analysis: {config.NUM_FRAMES_PER_VIDEO} frames extracted")
                print("  - Code generation: QWEN3-VL")
                print("  - Cost: R$ 0 (completely free!)")
                return create_local_llm(mode="qwen_pure", prompts_dir=prompts_dir)
            elif choice == '6':
                print("\n[LOCAL HYBRID] Loading LLaVA + QWEN3-VL (this may take 60-90s)...")
                print("  - Video analysis: LLaVA-NeXT-Video (native video)")
                print("  - Code generation: QWEN3-VL")
                print("  - Cost: R$ 0 (completely free!)")
                return create_local_llm(mode="hybrid", prompts_dir=prompts_dir)
            else:
                print("Invalid choice. Please select 1-7.")
        except ValueError:
            print("Invalid input. Please enter a number between 1-7.")
        except KeyboardInterrupt:
            print("\n\nExiting...")
            sys.exit(0)


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description='ECPG Evolution System - Automatic Controller Generation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode (recommended)
  python main.py
  
  # Specify environment only (interactive LLM selection)
  python main.py --env HalfCheetah-v5
  
  # Cloud: Specify provider directly
  python main.py --env HalfCheetah-v5 --provider claude --model haiku
  
  # Cloud: Use hybrid system
  python main.py --env HalfCheetah-v5 --hybrid
  
  # Local: Use QWEN3-VL pure
  python main.py --env LunarLander-v3 --local --local-mode qwen_pure
  
  # Local: Use LLaVA + QWEN3-VL hybrid
  python main.py --env Reacher-v5 --local --local-mode hybrid
        """
    )
    
    # Optional arguments
    parser.add_argument('--env', type=str,
                       help='Environment name (if not specified, interactive menu will appear)')
    
    # LLM selection
    parser.add_argument('--provider', type=str, choices=['claude', 'openai', 'gemini', 'ollama'],
                       help='LLM provider (if not specified, interactive menu will appear)')
    parser.add_argument('--model', type=str,
                       help='Model key (sonnet, opus, haiku, gpt4, gpt4o, gpt4omini, flash, etc)')
    parser.add_argument('--hybrid', action='store_true',
                       help='Use cloud hybrid system (Gemini + Haiku)')
    parser.add_argument('--ollama', action='store_true',
                       help='Use Ollama server with hybrid architecture from config.py (recommended for local)')
    parser.add_argument('--local', action='store_true',
                       help='Use local LLM direct via PyTorch (requires compatible GPU)')
    parser.add_argument('--local-mode', type=str, 
                       choices=['qwen_pure', 'hybrid'],
                       default='qwen_pure',
                       help=f'Local LLM mode: qwen_pure ({config.NUM_FRAMES_PER_VIDEO} frames) or hybrid (LLaVA+QWEN)')
    
    # Evolution parameters (optional overrides)
    parser.add_argument('--generations', type=int,
                       help=f'Number of generations (default: {config.NUM_GENERATIONS})')
    parser.add_argument('--population', type=int,
                       help=f'Population size (default: {config.POPULATION_SIZE})')
    
    # Ablation study parameters (feature toggles)
    parser.add_argument('--elitism', action='store_true', default=None,
                       help='Enable elitism strategy')
    parser.add_argument('--no-elitism', action='store_true',
                       help='Disable elitism strategy')
    parser.add_argument('--elitism-count', type=int,
                       help='Number of elite policies to preserve')
    
    parser.add_argument('--aggressive-mutation', action='store_true', default=None,
                       help='Enable aggressive mutation')
    parser.add_argument('--no-aggressive-mutation', action='store_true',
                       help='Disable aggressive mutation')
    parser.add_argument('--aggressive-mutation-count', type=int,
                       help='Number of aggressive mutations per generation')
    
    parser.add_argument('--video-analysis', action='store_true', default=None,
                       help='Enable video analysis by LLM')
    parser.add_argument('--no-video-analysis', action='store_true',
                       help='Disable video analysis by LLM')
    
    parser.add_argument('--max-iterations', type=int,
                       help='Max iterations per population for refinement')
    
    parser.add_argument('--detailed-metrics', action='store_true', default=None,
                       help='Enable detailed task-specific metrics')
    parser.add_argument('--no-detailed-metrics', action='store_true',
                       help='Disable detailed task-specific metrics')
    
    parser.add_argument('--demo-video', action='store_true', default=None,
                       help='Enable demo video usage')
    parser.add_argument('--no-demo-video', action='store_true',
                       help='Disable demo video usage')
    
    # Other options
    parser.add_argument('--no-parallel', action='store_true',
                       help='Disable parallel execution')
    parser.add_argument('--video-mode', type=str, choices=['all', 'last_only', 'every_n', 'median'],
                       help='Video analysis mode (overrides config)')
    parser.add_argument('--resume', action='store_true',
                       help='Automatically resume from checkpoint if exists')
    parser.add_argument('--run-dir', type=str,
                       help='Use existing run directory (for resuming)')
    
    args = parser.parse_args()
    
    # Print banner
    print("\n" + "="*80)
    print("ECPG EVOLUTION SYSTEM")
    print("Automatic Controller Generation with LLM-guided Evolution")
    print("="*80)
    print()
    
    # Select environment (interactive if not specified)
    if args.env:
        env_name = args.env
        print(f"Environment: {env_name} (from command line)")
    else:
        env_name = select_environment()
    
    # Setup run ID - use existing directory or create new
    if args.run_dir:
        run_id = os.path.basename(args.run_dir)
        print(f"Run ID: {run_id} (from --run-dir)")
    else:
        run_id = f"{env_name}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        print(f"Run ID: {run_id}")
    print()
    
    # Create run-specific directory structure
    run_output_dir = os.path.join('outputs', run_id)
    os.makedirs(run_output_dir, exist_ok=True)
    
    # Update config paths to use run-specific directories
    config.LOG_DIR = os.path.join(run_output_dir, 'logs')
    config.REPORT_DIR = os.path.join(run_output_dir, 'reports')
    config.POLICY_DIR = os.path.join(run_output_dir, 'policies')
    config.VIDEO_DIR = os.path.join(run_output_dir, 'videos')
    config.PROMPTS_DIR = os.path.join(run_output_dir, 'prompts')
    
    # Create all subdirectories
    os.makedirs(config.LOG_DIR, exist_ok=True)
    os.makedirs(config.REPORT_DIR, exist_ok=True)
    os.makedirs(config.POLICY_DIR, exist_ok=True)
    os.makedirs(config.VIDEO_DIR, exist_ok=True)
    os.makedirs(config.PROMPTS_DIR, exist_ok=True)
    
    print(f"[SETUP] Output directory: {run_output_dir}")
    print()
    
    # Override config if specified
    if args.generations:
        config.NUM_GENERATIONS = args.generations
        print(f"[OVERRIDE] Generations: {args.generations}")
    
    if args.population:
        config.POPULATION_SIZE = args.population
        print(f"[OVERRIDE] Population: {args.population}")
    
    if args.video_mode:
        config.VIDEO_ANALYSIS_MODE = args.video_mode
        print(f"[OVERRIDE] Video Analysis Mode: {args.video_mode}")
    
    if args.no_parallel:
        config.USE_PARALLEL = False
        print(f"[OVERRIDE] Parallel execution: DISABLED")
    
    # Ablation study overrides
    if args.elitism:
        config.ELITISM_ENABLED = True
        print(f"[OVERRIDE] Elitism: ENABLED")
    elif args.no_elitism:
        config.ELITISM_ENABLED = False
        config.ELITISM_COUNT = 0
        print(f"[OVERRIDE] Elitism: DISABLED")
    
    if args.elitism_count is not None:
        config.ELITISM_COUNT = args.elitism_count
        print(f"[OVERRIDE] Elitism Count: {args.elitism_count}")
    
    if args.aggressive_mutation:
        config.AGGRESSIVE_MUTATION_ENABLED = True
        print(f"[OVERRIDE] Aggressive Mutation: ENABLED")
    elif args.no_aggressive_mutation:
        config.AGGRESSIVE_MUTATION_ENABLED = False
        config.AGGRESSIVE_MUTATION_COUNT = 0
        print(f"[OVERRIDE] Aggressive Mutation: DISABLED")
    
    if args.aggressive_mutation_count is not None:
        config.AGGRESSIVE_MUTATION_COUNT = args.aggressive_mutation_count
        print(f"[OVERRIDE] Aggressive Mutation Count: {args.aggressive_mutation_count}")
    
    if args.video_analysis:
        config.VIDEO_ANALYSIS_BY_LLM = True
        print(f"[OVERRIDE] Video Analysis: ENABLED")
    elif args.no_video_analysis:
        config.VIDEO_ANALYSIS_BY_LLM = False
        print(f"[OVERRIDE] Video Analysis: DISABLED")
    
    if args.max_iterations is not None:
        config.MAX_ITERATIONS_PER_POPULATION = args.max_iterations
        print(f"[OVERRIDE] Max Iterations: {args.max_iterations}")
    
    if args.detailed_metrics:
        config.SHOW_DETAILED_METRICS = True
        print(f"[OVERRIDE] Detailed Metrics: ENABLED")
    elif args.no_detailed_metrics:
        config.SHOW_DETAILED_METRICS = False
        print(f"[OVERRIDE] Detailed Metrics: DISABLED")
    
    if args.demo_video:
        config.USE_DEMO_VIDEO = True
        print(f"[OVERRIDE] Demo Video: ENABLED")
    elif args.no_demo_video:
        config.USE_DEMO_VIDEO = False
        print(f"[OVERRIDE] Demo Video: DISABLED")
    
    # Scrape environment info
    print("\n" + "="*80)
    print("SCRAPING ENVIRONMENT INFORMATION")
    print("="*80)
    scraper = EnvironmentScraper()
    env_info = scraper.get_environment_info(env_name)
    print(f"Environment loaded: {env_info['name']}")
    print(f"Action space: {env_info['action_dims']} dimensions")
    print(f"Observation space: {env_info['obs_dims']} dimensions")
    
    # Initialize LLM (interactive if not specified)
    print("\n" + "="*80)
    print("INITIALIZING LLM")
    print("="*80)
    
    # Priority order: ollama > local > hybrid > provider+model > interactive
    if args.ollama:
        # Use Ollama server with hybrid architecture from config.py
        print(f"[OLLAMA] Using Ollama with hybrid architecture from config.py")
        print(f"  USE_HYBRID_LLM_SYSTEM = {config.USE_HYBRID_LLM_SYSTEM}")
        print(f"  Video Analysis: {config.VIDEO_ANALYSIS_LLM_PROVIDER} / {config.VIDEO_ANALYSIS_LLM_MODEL}")
        print(f"  Code Generation: {config.CODE_GENERATION_LLM_PROVIDER} / {config.CODE_GENERATION_LLM_MODEL}")
        llm = create_llm_manager()
    elif args.local:
        # Use local LLM direct (QWEN3-VL via PyTorch - requires compatible GPU)
        print(f"[LOCAL] Using local LLM direct (PyTorch): {args.local_mode}")
        llm = create_local_llm(mode=args.local_mode, prompts_dir=config.PROMPTS_DIR)
    elif args.hybrid:
        # Use cloud hybrid system
        print("[HYBRID] Using cloud hybrid system (Gemini + Haiku)")
        llm = HybridLLMWrapper()
    elif args.provider == 'ollama' and args.model:
        # Use Ollama directly (already configured in config.py)
        print(f"[OLLAMA] Using Ollama model: {args.model}")
        # Ollama is already configured via config.py, just use LLMManager
        from llm_manager import LLMManager
        llm = LLMManager('ollama', args.model)
    elif args.provider and args.model:
        # Use specified cloud provider/model
        print(f"[CLOUD] Using {args.provider} / {args.model}")
        llm = LLMManager(args.provider, args.model)
    else:
        # Interactive selection
        print(f"[DEBUG] About to call select_llm_interactive")
        print(f"[DEBUG] config.PROMPTS_DIR = '{config.PROMPTS_DIR}'")
        print(f"[DEBUG] Absolute: '{os.path.abspath(config.PROMPTS_DIR)}'")
        llm = select_llm_interactive(prompts_dir=config.PROMPTS_DIR)
    
    print("LLM initialized successfully!")
    
    # Initialize logger
    from logger import EvolutionLogger
    logger = EvolutionLogger(run_output_dir)
    
    # Check for existing checkpoint
    checkpoint_mgr = CheckpointManager(run_output_dir)
    
    # Auto-resume if --resume flag is set, otherwise prompt user
    if args.resume:
        should_resume = checkpoint_mgr.checkpoint_exists()
        checkpoint_data = checkpoint_mgr.load_checkpoint() if should_resume else None
        if should_resume:
            print(f"[AUTO-RESUME] Resuming from Gen {checkpoint_data.get('generation', 0)}, Pop {checkpoint_data.get('population_idx', 0)}")
    else:
        should_resume, checkpoint_data = prompt_user_for_recovery(checkpoint_mgr)
    
    # Initialize evolution engine
    print("\n" + "="*80)
    print("INITIALIZING EVOLUTION ENGINE")
    print("="*80)
    engine = EvolutionEngine(
        llm_manager=llm,
        env_name=env_name,
        env_info=env_info,
        logger=logger,
        checkpoint_mgr=checkpoint_mgr
    )
    
    # Run evolution
    print("\n" + "="*80)
    print("STARTING EVOLUTION")
    print("="*80)
    print(f"Generations: {config.NUM_GENERATIONS}")
    print(f"Population: {config.POPULATION_SIZE}")
    print(f"Episodes per eval: {config.EPISODES_PER_EVAL}")
    print(f"Parallel: {config.USE_PARALLEL}")
    if config.USE_PARALLEL:
        print(f"Workers: {config.MAX_WORKERS}")
    print("="*80)
    print()
    
    try:
        # Run evolution (método correto é run_full_evolution)
        evolution_results = engine.run_full_evolution(should_resume=should_resume, checkpoint_data=checkpoint_data)
        all_generations = evolution_results['generations']
        
        # Find best policy across all generations
        best_reward = -float('inf')
        best_gen = 0
        best_pop = 0
        
        for gen_idx, generation in enumerate(all_generations):
            for policy in generation:
                # Skip if policy is not a dict (error case)
                if not isinstance(policy, dict):
                    continue
                if policy['reward'] > best_reward:
                    best_reward = policy['reward']
                    best_gen = gen_idx
                    best_pop = policy['pop_num']
        
        results = {
            'all_generations': all_generations,
            'best_reward': best_reward,
            'best_generation': best_gen,
            'best_population': best_pop
        }
        
        print("\n" + "="*80)
        print("EVOLUTION COMPLETE!")
        print("="*80)
        print(f"Best reward: {results['best_reward']:.2f}")
        print(f"Best generation: {results['best_generation']}")
        print(f"Best population: {results['best_population']}")
        print()
        
        # Generate reports
        print("Generating reports...")
        from reporter import ReportGenerator
        reporter = ReportGenerator(run_output_dir, env_name)
        reporter.generate_all_reports(all_generations, evolution_results)
        
        print("\n" + "="*80)
        print("ALL DONE!")
        print("="*80)
        print(f"Results saved to: {run_output_dir}")
        print()
        
        # Clear checkpoint on success if configured
        if config.CHECKPOINT_CLEAR_ON_SUCCESS:
            checkpoint_mgr.clear()
            print("[CHECKPOINT] Cleared checkpoint (success)")
        
    except KeyboardInterrupt:
        print("\n\n" + "="*80)
        print("INTERRUPTED BY USER")
        print("="*80)
        print("Checkpoint saved. You can resume later.")
        sys.exit(1)
    except Exception as e:
        print("\n\n" + "="*80)
        print("ERROR OCCURRED")
        print("="*80)
        print(f"Error: {e}")
        print("Checkpoint saved. You can resume later.")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
