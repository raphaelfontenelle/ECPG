"""
Evolution Logic - UPDATED VERSION
- Parallel execution with threads
- Elitism (preserve best policies)
- Best reward selection
- WITH CORRECT GEN/POP TRACKING for prompts
- FIXED: Selection weight exponent uses config value
- NEW: Aggressive mutation slots (2 and 3)
"""

import random
import numpy as np
import os
from typing import List, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import config
from llm_manager import LLMManager
from executor import PolicyExecutor
from logger import EvolutionLogger
from checkpoint_manager import CheckpointManager, prompt_user_for_recovery, AutoSaveWrapper
import time


class EvolutionEngine:
    def __init__(self, llm_manager: LLMManager, env_name: str, env_info: Dict, logger: EvolutionLogger, checkpoint_mgr: CheckpointManager):
        """
        Initialize evolution engine
        
        Args:
            llm_manager: LLM manager instance
            env_name: Environment name
            env_info: Environment information
            logger: Logger instance
            checkpoint_mgr: Checkpoint manager instance
        """
        self.llm = llm_manager
        self.env_name = env_name
        self.env_info = env_info
        self.logger = logger
        self.checkpoint_mgr = checkpoint_mgr
        self.executor = PolicyExecutor(env_name)
        
        # Track best reward across ALL iterations of ALL populations
        self.best_reward_ever = -float('inf')
        self.best_policy_ever = None
        self.best_policy_info = None  # {'generation': gen, 'population': pop, 'iteration': iter}
    
    def evolve_single_policy(self, initial_code: str, gen_num: int, pop_num: int) -> Tuple[str, float]:
        """
        Evolve a single policy until convergence
        
        Args:
            initial_code: Starting policy code
            gen_num: Generation number
            pop_num: Population number
            
        Returns:
            Tuple of (best_code, best_reward)
        """
        current_code = initial_code
        iteration = 0
        recent_rewards = []
        best_reward = -float('inf')
        best_code = current_code
        
        self.logger.log_population_start(gen_num, pop_num)
        
        # Step 1: Fix errors until code runs (if enabled)
        if not config.ENABLE_CODE_FIX:
            print(f"    [Gen {gen_num} Pop {pop_num}] Code fixing disabled (ENABLE_CODE_FIX=False). Testing initial code only...", flush=True)
            video_name = f"gen{gen_num}_pop{pop_num}_initial"
            success, results, error = self.executor.execute_policy(
                current_code,
                record_video=True,
                video_name=video_name,
                generation_number=gen_num
            )
            
            if success:
                print(f"    [Gen {gen_num} Pop {pop_num}] Initial code works!", flush=True)
                best_reward = results['avg']
                best_code = current_code
                iteration = 1
            else:
                print(f"    [Gen {gen_num} Pop {pop_num}] Initial code failed. No fixing allowed. Error: {error[:100]}...", flush=True)
                self.logger.log_population_end(gen_num, pop_num, best_reward)
                return best_code, best_reward
        else:
            print(f"    [Gen {gen_num} Pop {pop_num}] Fixing errors...", flush=True)
            no_progress_count = 0
            previous_error = None
            
            for retry in range(config.MAX_ERROR_FIX_RETRIES):
                video_name = f"gen{gen_num}_pop{pop_num}_fix{retry}"
                success, results, error = self.executor.execute_policy(
                    current_code,
                    record_video=True,
                    video_name=video_name,
                    generation_number=gen_num
                )
            
                if success:
                    print(f"    [Gen {gen_num} Pop {pop_num}] [*] Code runs successfully after {retry+1} attempts!", flush=True)
                    recent_rewards.append(results['avg'])
                    best_reward = results['avg']
                    best_code = current_code
                    
                    import os
                    policy_path = os.path.join(config.POLICY_DIR, f"gen{gen_num}_pop{pop_num}_iter{iteration}.py")
                    with open(policy_path, 'w') as f:
                        f.write(best_code)
                    
                    self.logger.log_iteration(gen_num, pop_num, iteration, results, current_code)
                    iteration += 1
                    break
                else:
                    print(f"    [Gen {gen_num} Pop {pop_num}] [*] Error (attempt {retry+1}/{config.MAX_ERROR_FIX_RETRIES}): {error[:100]}...", flush=True)
                    self.logger.log_iteration(gen_num, pop_num, iteration, None, current_code, error)
                    
                    if previous_error is not None and error == previous_error:
                        no_progress_count += 1
                        print(f"    [Gen {gen_num} Pop {pop_num}] [*][*]  Same error repeated ({no_progress_count}/{config.NO_PROGRESS_THRESHOLD})", flush=True)
                        
                        if no_progress_count >= config.NO_PROGRESS_THRESHOLD:
                            print(f"    [Gen {gen_num} Pop {pop_num}] [*] No progress after {config.NO_PROGRESS_THRESHOLD} attempts with same error. Stopping.", flush=True)
                            break
                    else:
                        no_progress_count = 0
                    
                    previous_error = error
                    
                    try:
                        current_code = self.llm.fix_errors(
                            current_code, error, self.env_info,
                            gen_num=gen_num, pop_num=pop_num, iteration=iteration
                        )
                    except Exception as e:
                        print(f"    [Gen {gen_num} Pop {pop_num}] [*] LLM error: {str(e)}", flush=True)
                        break
                    iteration += 1
            else:
                print(f"    [Gen {gen_num} Pop {pop_num}] [*] Failed to fix errors after {config.MAX_ERROR_FIX_RETRIES} retries", flush=True)
                self.logger.log_population_end(gen_num, pop_num, best_reward)
                return best_code, best_reward
        
        if best_reward == -float('inf'):
            print(f"    [Gen {gen_num} Pop {pop_num}] [*][*]  No working policy found. Skipping improvement phase.", flush=True)
            self.logger.log_population_end(gen_num, pop_num, best_reward)
            return best_code, best_reward
        
        
        # Step 2: Improve until no improvement
        print(f"    [Gen {gen_num} Pop {pop_num}] Improving policy...", flush=True)
        iterations_since_best = 0
        max_iterations = config.MAX_ITERATIONS_PER_POPULATION  # Use from config
        
        while iterations_since_best < config.NO_IMPROVEMENT_THRESHOLD and iteration < max_iterations:
            video_name = f"gen{gen_num}_pop{pop_num}_iter{iteration}"
            print(f"    [Gen {gen_num} Pop {pop_num}] [DEBUG] Starting video recording: {video_name}", flush=True)
            
            # SEMPRE gravar vaa"deo (usando execute_policy que funciona!)
            print(f"    [Gen {gen_num} Pop {pop_num}] Executing with video recording...", flush=True)
            success, video_results, error = self.executor.execute_policy(
                current_code,
                record_video=True,
                video_name=video_name,
                generation_number=gen_num
            )
            
            if success:
                video_path = os.path.join(self.executor.video_dir, f'{video_name}.mp4')
                print(f"    [Gen {gen_num} Pop {pop_num}] [VIDEO] Video: {video_name}.mp4", flush=True)
            else:
                print(f"    [Gen {gen_num} Pop {pop_num}] [*][*]  Execution failed: {error}", flush=True)
                video_results = None
                video_path = None
            
            # Determine if we should analyze video in this iteration
            should_analyze_video = False
            
            if config.VIDEO_ANALYSIS_BY_LLM and video_path:
                if config.VIDEO_ANALYSIS_MODE == "all":
                    # Analyze every iteration (original behavior)
                    should_analyze_video = True
                elif config.VIDEO_ANALYSIS_MODE == "last_only":
                    # Only analyze in the last iteration
                    should_analyze_video = (iteration == max_iterations - 1)
                elif config.VIDEO_ANALYSIS_MODE == "median":
                    # Analyze video of median episode (always analyze when available)
                    should_analyze_video = True
                elif config.VIDEO_ANALYSIS_MODE == "every_n":
                    # Analyze every N iterations
                    should_analyze_video = ((iteration + 1) % config.VIDEO_ANALYSIS_EVERY_N == 0)
            
            # Perform video analysis if needed
            visual_feedback_text = ""
            reference_demo_analysis = ""
            video_to_send = None
            
            if should_analyze_video:
                print(f"    [Gen {gen_num} Pop {pop_num}] [VIDEO ANALYSIS] Analyzing video (mode: {config.VIDEO_ANALYSIS_MODE}, iter: {iteration+1}/{max_iterations})", flush=True)
                
                # ANALYZE REFERENCE DEMO FIRST (if available and enabled)
                # Use CACHED analysis if available to save API calls!
                if config.USE_DEMO_VIDEO:
                    demo_path = config.get_demo_video_path(self.env_info['name'])
                    if os.path.exists(demo_path):
                        # Check for cached demo analysis
                        cache_file = os.path.join(config.PROMPTS_DIR, f"{self.env_info['name']}_demo_analysis.txt")
                        
                        if os.path.exists(cache_file):
                            # Use cached analysis
                            print(f"    [Gen {gen_num} Pop {pop_num}] [DEMO ANALYSIS] Using cached analysis", flush=True)
                            try:
                                with open(cache_file, 'r', encoding='utf-8') as f:
                                    reference_demo_analysis = f.read()
                            except Exception as e:
                                print(f"    [Gen {gen_num} Pop {pop_num}] [DEMO ANALYSIS] a Cache read failed: {str(e)}", flush=True)
                        
                        # If no cache or cache failed, analyze and save
                        if not reference_demo_analysis:
                            try:
                                print(f"    [Gen {gen_num} Pop {pop_num}] [DEMO ANALYSIS] Analyzing reference demo (will cache)...", flush=True)
                                reference_demo_analysis = self.llm.analyze_video(
                                    demo_path,
                                    self.env_info,
                                    gen_num=gen_num,
                                    pop_num=pop_num,
                                    iteration=iteration,
                                    is_reference=True  # Flag to indicate this is reference demo
                                )
                                
                                # Check if analysis was successful
                                if not reference_demo_analysis or "Error analyzing" in reference_demo_analysis:
                                    print(f"    [Gen {gen_num} Pop {pop_num}] [DEMO ANALYSIS] a Analysis blocked/failed, using generic description", flush=True)
                                    reference_demo_analysis = (
                                        f"A well-trained agent successfully completing the {self.env_info['name']} task. "
                                        "The reference demonstrates optimal control strategies and movement patterns. "
                                        "Study the current behavior and try to replicate efficient, smooth movements toward the goal."
                                    )
                                
                                # Save to cache for future use
                                try:
                                    os.makedirs(config.PROMPTS_DIR, exist_ok=True)
                                    # Use UTF-8 encoding to handle special characters
                                    with open(cache_file, 'w', encoding='utf-8') as f:
                                        # Remove emojis and special characters that cause issues
                                        clean_text = reference_demo_analysis.encode('ascii', 'ignore').decode('ascii')
                                        f.write(clean_text)
                                    print(f"    [Gen {gen_num} Pop {pop_num}] [DEMO ANALYSIS] Analysis cached for reuse", flush=True)
                                except Exception as e:
                                    print(f"    [Gen {gen_num} Pop {pop_num}] [DEMO ANALYSIS] a Cache save failed: {str(e)}", flush=True)
                            except Exception as e:
                                print(f"    [Gen {gen_num} Pop {pop_num}] [DEMO ANALYSIS] Failed: {str(e)}", flush=True)
                                # Use generic fallback description
                                reference_demo_analysis = (
                                    f"Reference demo for {self.env_info['name']} shows optimal control. "
                                    "Focus on smooth, efficient movements toward the target goal."
                                )
                
                # THEN ANALYZE CURRENT POLICY
                try:
                    llm_video_description = self.llm.analyze_video(
                        video_path,
                        self.env_info,
                        gen_num=gen_num,
                        pop_num=pop_num,
                        iteration=iteration
                    )
                    visual_feedback_text = llm_video_description
                    # DUAL-VIDEO FIX: Send video to improve_policy for dual-video comparison
                    video_to_send = video_path if config.SEND_FULL_VIDEO else None
                except Exception as e:
                    print(f"    [Gen {gen_num} Pop {pop_num}] [*] Video analysis failed: {str(e)}", flush=True)
                    visual_feedback_text = "Video analysis failed"
            else:
                print(f"    [Gen {gen_num} Pop {pop_num}] [SKIP] Video analysis skipped (mode: {config.VIDEO_ANALYSIS_MODE}, iter: {iteration+1}/{max_iterations})", flush=True)
                # Use basic visual feedback from recording
                if video_results:
                    visual_feedback_text = video_results.get('visual_feedback', "Video recorded but not analyzed")
                else:
                    visual_feedback_text = "No visual feedback available"
            
            try:
                feedback = {
                    'avg': results['avg'],
                    'best': results['best'],
                    'best_historical': best_reward,  # Best reward across ALL iterations of THIS population
                    'best_reward_ever': self.best_reward_ever,  # Best reward GLOBAL (all generations/populations)
                    'episode_rewards': results['episode_rewards'],
                    'visual_feedback': visual_feedback_text,
                    'reference_demo_analysis': reference_demo_analysis,  # NEW!
                    'metrics': results.get('metrics', None),  # ADD METRICS!
                    'rejected': results.get('rejected', False),  # ADD REJECTION STATUS!
                    'rejection_reason': results.get('rejection_reason', '')  # ADD REJECTION REASON!
                }
                
                improved_code = self.llm.improve_policy(
                    current_code, 
                    feedback, 
                    self.env_info,
                    video_path=video_to_send,  # Only send if not already analyzed
                    gen_num=gen_num,
                    pop_num=pop_num,
                    iteration=iteration
                )
            except Exception as e:
                print(f"    [Gen {gen_num} Pop {pop_num}] [*] LLM error during improvement: {str(e)}", flush=True)
                break
            
            video_name_test = f"gen{gen_num}_pop{pop_num}_iter{iteration}_test"
            success, new_results, error = self.executor.execute_policy(
                improved_code,
                record_video=True,
                video_name=video_name_test,
                generation_number=gen_num
            )
            
            if success:
                self.logger.log_iteration(gen_num, pop_num, iteration, new_results, improved_code)
                
                if new_results['avg'] > best_reward:
                    best_reward = new_results['avg']
                    best_code = improved_code
                    
                    import os
                    policy_path = os.path.join(config.POLICY_DIR, f"gen{gen_num}_pop{pop_num}_iter{iteration}.py")
                    with open(policy_path, 'w') as f:
                        f.write(best_code)
                    
                    iterations_since_best = 0
                    print(f"    [Gen {gen_num} Pop {pop_num}] [*] New best reward: {best_reward:.2f}", flush=True)
                else:
                    iterations_since_best += 1
                    print(f"    [Gen {gen_num} Pop {pop_num}] [*] No improvement: {iterations_since_best}/{config.NO_IMPROVEMENT_THRESHOLD}", flush=True)

                
                current_code = improved_code
                results = new_results
            else:
                print(f"    [Gen {gen_num} Pop {pop_num}] [*] Improved code has errors: {error[:100]}...", flush=True)
                self.logger.log_iteration(gen_num, pop_num, iteration, None, improved_code, error)
                iterations_since_best += 1
            
            iteration += 1
        
        if iteration >= max_iterations:
            print(f"    [Gen {gen_num} Pop {pop_num}] [*] Max iterations ({max_iterations}) reached. Best reward: {best_reward:.2f}", flush=True)
        else:
            print(f"    [Gen {gen_num} Pop {pop_num}] [*] Converged! Best reward: {best_reward:.2f}", flush=True)
        self.logger.log_population_end(gen_num, pop_num, best_reward)
        return best_code, best_reward
    
    def _evolve_population_wrapper(self, args):
        """Wrapper for parallel execution with on-the-fly variation generation"""
        gen_num, pop_num, base_code = args
        
        # For generation 0:
        # - Pop 0: use initial policy as-is
        # - Pops 1-15: generate variation from pop 0's initial policy
        if gen_num == 0 and pop_num > 0:
            print(f"  [Pop {pop_num}] Generating variation from initial policy...", flush=True)
            try:
                code = self.llm.generate_variation(
                    base_code,
                    self.env_info,
                    gen_num=gen_num,
                    pop_num=pop_num
                )
                print(f"  [Pop {pop_num}] [*] Variation generated, starting evolution...", flush=True)
            except Exception as e:
                print(f"  [Pop {pop_num}] [*][*] Error generating variation: {str(e)}")
                code = base_code  # Fallback to base code
        else:
            code = base_code
        
        return pop_num, self.evolve_single_policy(code, gen_num, pop_num)
    
    def run_full_evolution(self, should_resume=False, checkpoint_data=None):
        """
        Run complete evolutionary algorithm WITH PARALLELIZATION, ELITISM, AND AGGRESSIVE MUTATION
        
        Args:
            should_resume: Whether to resume from checkpoint (decided by main.py)
            checkpoint_data: Checkpoint data if resuming (from main.py)
        
        Returns:
            Dictionary with final results
        """
        #  VALIDATE CONFIGURATION
        total_slots_needed = config.ELITISM_COUNT + config.AGGRESSIVE_MUTATION_COUNT
        if total_slots_needed > config.POPULATION_SIZE:
            print(f"\n  WARNING: ELITISM_COUNT ({config.ELITISM_COUNT}) + AGGRESSIVE_MUTATION_COUNT ({config.AGGRESSIVE_MUTATION_COUNT}) = {total_slots_needed}")
            print(f"  This exceeds POPULATION_SIZE ({config.POPULATION_SIZE})!")
            print(f"  Adjusting to fit within population size...")
            
            # Adjust counts to fit
            if config.POPULATION_SIZE >= 2:
                config.ELITISM_COUNT = min(config.ELITISM_COUNT, config.POPULATION_SIZE // 2)
                config.AGGRESSIVE_MUTATION_COUNT = config.POPULATION_SIZE - config.ELITISM_COUNT
            else:
                config.ELITISM_COUNT = 0
                config.AGGRESSIVE_MUTATION_COUNT = config.POPULATION_SIZE
            
            print(f" Adjusted: ELITISM_COUNT={config.ELITISM_COUNT}, AGGRESSIVE_MUTATION_COUNT={config.AGGRESSIVE_MUTATION_COUNT}\n")
        
        print("\n" + "="*80, flush=True)
        print("STARTING EVOLUTIONARY ALGORITHM", flush=True)
        print("="*80, flush=True)
        print(f"Configuration: POPULATION_SIZE={config.POPULATION_SIZE}, ELITISM={config.ELITISM_COUNT}, AGGRESSIVE={config.AGGRESSIVE_MUTATION_COUNT}")
        print("="*80, flush=True)

        # CHECKPOINT SYSTEM SETUP
        # Use the checkpoint manager passed in __init__
        auto_save = AutoSaveWrapper(self.checkpoint_mgr)
        
        # Use checkpoint data passed from main.py (already decided there)
        checkpoint_state = checkpoint_data
        
        # Variables for recovery
        start_gen = 0
        start_pop = 0
        all_generations = []
        elite_policies = []
        
        if should_resume and checkpoint_state:
            start_gen = checkpoint_state['generation']
            start_pop = checkpoint_state['population_idx']
            all_generations = checkpoint_state.get('all_generations', [])
            elite_policies = checkpoint_state.get('elite_policies', [])
            
            # Recover global best tracking
            self.best_reward_ever = checkpoint_state.get('best_reward_ever', -float('inf'))
            self.best_policy_ever = checkpoint_state.get('best_policy_ever', None)
            self.best_policy_info = checkpoint_state.get('best_policy_info', None)
            
            print(f"\n[RECOVERY] Resuming from Gen {start_gen}, Pop {start_pop}")
            if self.best_reward_ever > -float('inf'):
                print(f"[RECOVERY] Best reward ever: {self.best_reward_ever:.2f}")
            
            # CRITICAL FIX: Rebuild logger with previous generations
            print(f"[RECOVERY] Rebuilding logger with {len(all_generations)} previous generations...")
            for past_gen in range(len(all_generations)):
                self.logger.log_generation_start(past_gen)
                for past_pop in all_generations[past_gen]:
                    pop_num = past_pop.get('pop_num', 0)
                    reward = past_pop.get('reward', -float('inf'))
                    self.logger.log_population_start(past_gen, pop_num)
                    self.logger.log_population_end(past_gen, pop_num, reward)
                self.logger.log_generation_end(past_gen)
            print(f"[RECOVERY] Logger rebuilt with {len(all_generations)} generations and {len(elite_policies)} elite(s)")
        else:
            # Reset global best tracking for new run
            self.best_reward_ever = -float('inf')
            self.best_policy_ever = None
            self.best_policy_info = None
        
        for gen_num in range(start_gen, config.NUM_GENERATIONS):
            print(f"\n{'='*80}", flush=True)
            print(f"GENERATION {gen_num + 1}/{config.NUM_GENERATIONS}", flush=True)
            print(f"{'='*80}", flush=True)
            
            self.logger.log_generation_start(gen_num)
            generation_policies = []
            
            # RECOVERY: Check if we have partial results from this generation
            if should_resume and gen_num == start_gen and len(all_generations) > gen_num:
                # We crashed mid-generation and have some policies already evaluated
                generation_policies = all_generations[gen_num]
                print(f"[RECOVERY] Recovered {len(generation_policies)} policies from incomplete generation {gen_num}")
                # Remove this generation so we can complete it
                all_generations = all_generations[:gen_num]
                should_resume = False  # Only recover once
            
            if gen_num == 0:
                # Initial generation - create new policies
                print("Creating initial population...", flush=True)
                
                if config.USE_PARALLEL:
                    print(f"Using {config.MAX_WORKERS} parallel threads", flush=True)
                    
                    # Check which populations are already evaluated (from recovery)
                    evaluated_pops = {p['pop_num'] for p in generation_policies}
                    remaining_pops = [pop_num for pop_num in range(config.POPULATION_SIZE) 
                                     if pop_num not in evaluated_pops]
                    
                    # PATCH: Se temos politicas existentes (recovery), reutilizar uma como template
                    if generation_policies:
                        print(f"[RECOVERY] Reusing existing policy as template (avoiding new LLM call)", flush=True)
                        initial_code = generation_policies[0]['code']
                        print(f"[*] Template reused - will be evolved for {len(remaining_pops)} remaining populations", flush=True)
                    else:
                        # Primeira execucao - precisa gerar nova politica
                        try:
                            initial_code = self.llm.generate_initial_policy(
                                self.env_info, 
                                gen_num=gen_num, 
                                pop_num=0
                            )
                            print(f"[*] Initial policy generated - will be evolved {config.POPULATION_SIZE}x in parallel", flush=True)
                        except Exception as e:
                            print(f"[*] Error generating initial policy: {str(e)}")
                            initial_code = ''
                    
                    if remaining_pops:
                        print(f"[*] Evaluating {len(remaining_pops)} remaining populations (skipping {len(evaluated_pops)} already done)", flush=True)
                        initial_codes = [(gen_num, pop_num, initial_code) 
                                        for pop_num in remaining_pops]
                    else:
                        print(f"[*] All populations already evaluated, skipping to next generation", flush=True)
                        initial_codes = []
                    
                    if initial_codes:
                        with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as executor:
                            futures = {executor.submit(self._evolve_population_wrapper, args): args[1] 
                                    for args in initial_codes}
                            
                            for future in as_completed(futures):
                                pop_num = futures[future]
                                try:
                                    pop_num, (best_code, best_reward) = future.result()
                                    
                                    # Update global best if this is better
                                    if best_reward > self.best_reward_ever:
                                        self.best_reward_ever = best_reward
                                        self.best_policy_ever = best_code
                                        self.best_policy_info = {'generation': gen_num, 'population': pop_num}
                                        print(f"    [GLOBAL BEST] New best reward ever: {best_reward:.2f} (Gen {gen_num}, Pop {pop_num})", flush=True)
                                    
                                    generation_policies.append({
                                        'code': best_code,
                                        'reward': best_reward,
                                        'pop_num': pop_num
                                    })
                                    print(f"  [*] Population {pop_num + 1} completed: reward={best_reward:.2f}", flush=True)
                                    
                                    # CHECKPOINT: Save progress if enough time has passed
                                    checkpoint_state = {
                                        'generation': gen_num,
                                        'population_idx': pop_num,
                                        'iteration': 0,
                                        'all_generations': all_generations + [generation_policies],  # Include current incomplete generation
                                        'elite_policies': elite_policies if config.ELITISM_ENABLED else [],
                                        'current_generation_incomplete': True  # Flag to indicate this generation is not complete
                                    }
                                    auto_save.maybe_save(checkpoint_state)
                                    
                                except Exception as e:
                                    print(f"  [*] Error in population {pop_num}: {str(e)}")
                                    generation_policies.append({
                                        'code': '',
                                        'reward': -float('inf'),
                                        'pop_num': pop_num
                                    })
                        
                        generation_policies.sort(key=lambda x: x['pop_num'])
                else:
                    # SEQUENTIAL EXECUTION
                    for pop_num in range(config.POPULATION_SIZE):
                        print(f"\n  Population {pop_num + 1}/{config.POPULATION_SIZE}", flush=True)
                        try:
                            initial_code = self.llm.generate_initial_policy(
                                self.env_info, 
                                gen_num=gen_num, 
                                pop_num=pop_num
                            )
                            best_code, best_reward = self.evolve_single_policy(initial_code, gen_num, pop_num)
                            
                            # Update global best if this is better
                            if best_reward > self.best_reward_ever:
                                self.best_reward_ever = best_reward
                                self.best_policy_ever = best_code
                                self.best_policy_info = {'generation': gen_num, 'population': pop_num}
                                print(f"    [GLOBAL BEST] New best reward ever: {best_reward:.2f} (Gen {gen_num}, Pop {pop_num})", flush=True)
                            
                            generation_policies.append({
                                'code': best_code,
                                'reward': best_reward,
                                'pop_num': pop_num
                            })
                            
                            # CHECKPOINT: Save progress if enough time has passed
                            checkpoint_state = {
                                'generation': gen_num,
                                'population_idx': pop_num,
                                'iteration': 0,
                                'all_generations': all_generations,
                                'elite_policies': elite_policies if config.ELITISM_ENABLED else []
                            }
                            auto_save.maybe_save(checkpoint_state)
                            
                        except Exception as e:
                            print(f"  [*] Error in population {pop_num}: {str(e)}")
                            generation_policies.append({
                                'code': '',
                                'reward': -float('inf'),
                                'pop_num': pop_num
                            })
            else:
                # Subsequent generations - ELITISM + AGGRESSIVE MUTATION + REGULAR MUTATION
                print("Generating new population from previous generation...", flush=True)
                prev_gen = all_generations[-1]
                
                # STEP 1: ELITISM - Slots 0-(ELITISM_COUNT-1)
                elitism_slots_filled = 0
                if config.ELITISM_ENABLED and elite_policies:
                    print(f"[*] Preserving top {len(elite_policies)} elite policies (slots 0-{len(elite_policies)-1})", flush=True)
                    for elite_idx, elite in enumerate(elite_policies):
                        generation_policies.append({
                            'code': elite['code'],
                            'reward': elite['reward'],
                            'pop_num': elite_idx
                        })
                        print(f"  [*] Elite slot {elite_idx}: reward={elite['reward']:.2f}", flush=True)
                        
                        # Log elite policy so it appears in reports
                        print(f"  [DEBUG] About to log elite {elite_idx} for gen {gen_num}", flush=True)
                        self.logger.log_population_start(gen_num, elite_idx)
                        print(f"  [DEBUG] Logged population_start for gen {gen_num}, pop {elite_idx}", flush=True)
                        self.logger.log_population_end(gen_num, elite_idx, elite['reward'])
                        print(f"  [DEBUG] Logged population_end for gen {gen_num}, pop {elite_idx}, reward={elite['reward']:.2f}", flush=True)
                    elitism_slots_filled = len(elite_policies)
                else:
                    # FIX: When ELITISM=False, generate normal mutations for slots 0-(ELITISM_COUNT-1)
                    if config.ELITISM_COUNT > 0:
                        print(f"[*] ELITISM disabled - generating normal mutations for slots 0-{config.ELITISM_COUNT-1}", flush=True)
                
                # STEP 2: AGGRESSIVE MUTATION - Slots 2-3 (or ELITISM_COUNT to ELITISM_COUNT+AGGRESSIVE_COUNT-1)
                aggressive_count = 0
                if config.AGGRESSIVE_MUTATION_ENABLED:
                    #  Ensure we don't exceed population size
                    max_aggressive = config.POPULATION_SIZE - config.ELITISM_COUNT
                    aggressive_count = min(config.AGGRESSIVE_MUTATION_COUNT, max_aggressive)
                    if aggressive_count > 0:
                        print(f"[*] Generating {aggressive_count} aggressive mutations (slots {config.ELITISM_COUNT}-{config.ELITISM_COUNT + aggressive_count - 1})", flush=True)
                
                # STEP 3: REGULAR MUTATION - Remaining slots
                regular_mutation_count = config.POPULATION_SIZE - config.ELITISM_COUNT - aggressive_count
                #  Ensure regular_mutation_count is not negative
                regular_mutation_count = max(0, regular_mutation_count)
                
                if regular_mutation_count > 0:
                    print(f"[*] Generating {regular_mutation_count} regular mutations (slots {config.ELITISM_COUNT + aggressive_count}-{config.POPULATION_SIZE - 1})", flush=True)
                
                # Check which populations are already evaluated (from recovery)
                evaluated_pops = {p['pop_num'] for p in generation_policies}
                
                if config.USE_PARALLEL:
                    # PARALLEL EXECUTION
                    print(f"Using {config.MAX_WORKERS} parallel threads", flush=True)
                    
                    # Generate variations
                    variation_codes = []
                    
                    # FIX: When ELITISM=False, generate variations for slots 0-(ELITISM_COUNT-1)
                    if not config.ELITISM_ENABLED and config.ELITISM_COUNT > 0:
                        for i in range(config.ELITISM_COUNT):
                            pop_num = i
                            if pop_num in evaluated_pops:
                                print(f"  [*] Skipping elitism slot {pop_num} (already evaluated)", flush=True)
                                continue
                            try:
                                base_policy = self._select_best_policy(prev_gen)
                                varied_code = self.llm.generate_variation(
                                    base_policy['code'],
                                    self.env_info,
                                    gen_num=gen_num,
                                    pop_num=pop_num,
                                    parent_reward=base_policy.get('reward')
                                )
                                variation_codes.append((gen_num, pop_num, varied_code))
                                print(f"  [*] Normal mutation for slot {pop_num} (ELITISM=False)", flush=True)
                            except Exception as e:
                                print(f"  [*] Error generating variation {pop_num}: {str(e)}")
                                variation_codes.append((gen_num, pop_num, ''))
                    
                    # Aggressive mutations (slots 2-3)
                    for i in range(aggressive_count):
                        pop_num = config.ELITISM_COUNT + i
                        if pop_num in evaluated_pops:
                            print(f"  [*] Skipping aggressive mutation slot {pop_num} (already evaluated)", flush=True)
                            continue
                        try:
                            base_policy = self._select_best_policy(prev_gen)
                            varied_code = self.llm.generate_aggressive_variation(
                                base_policy['code'], 
                                self.env_info,
                                gen_num=gen_num,
                                pop_num=pop_num
                            )
                            variation_codes.append((gen_num, pop_num, varied_code))
                            print(f"  [*] Aggressive mutation for slot {pop_num}", flush=True)
                        except Exception as e:
                            print(f"  [*] Error generating aggressive variation {pop_num}: {str(e)}")
                            variation_codes.append((gen_num, pop_num, ''))
                    
                    # Regular mutations (slots 4-15)
                    for i in range(regular_mutation_count):
                        pop_num = config.ELITISM_COUNT + aggressive_count + i
                        if pop_num in evaluated_pops:
                            print(f"  [*] Skipping regular mutation slot {pop_num} (already evaluated)", flush=True)
                            continue
                        try:
                            base_policy = self._select_best_policy(prev_gen)
                            varied_code = self.llm.generate_variation(
                                base_policy['code'],
                                self.env_info,
                                gen_num=gen_num,
                                pop_num=pop_num,
                                parent_reward=base_policy.get('reward')
                            )
                            variation_codes.append((gen_num, pop_num, varied_code))
                        except Exception as e:
                            print(f"  [*] Error generating variation {pop_num}: {str(e)}")
                            variation_codes.append((gen_num, pop_num, ''))
                    
                    # Evolve in parallel
                    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as executor:
                        futures = {executor.submit(self._evolve_population_wrapper, args): args[1] 
                                for args in variation_codes}
                        
                        for future in as_completed(futures):
                            pop_num = futures[future]
                            try:
                                pop_num, (best_code, best_reward) = future.result()
                                
                                # Update global best if this is better
                                if best_reward > self.best_reward_ever:
                                    self.best_reward_ever = best_reward
                                    self.best_policy_ever = best_code
                                    self.best_policy_info = {'generation': gen_num, 'population': pop_num}
                                    print(f"    [GLOBAL BEST] New best reward ever: {best_reward:.2f} (Gen {gen_num}, Pop {pop_num})", flush=True)
                                
                                generation_policies.append({
                                    'code': best_code,
                                    'reward': best_reward,
                                    'pop_num': pop_num
                                })
                                print(f"  [*] Population {pop_num} completed: reward={best_reward:.2f}", flush=True)
                                
                                # CHECKPOINT: Save progress if enough time has passed
                                checkpoint_state = {
                                    'generation': gen_num,
                                    'population_idx': pop_num,
                                    'iteration': 0,
                                    'all_generations': all_generations + [generation_policies],
                                    'elite_policies': elite_policies if config.ELITISM_ENABLED else [],
                                    'current_generation_incomplete': True  # Flag to indicate this generation is not complete
                                }
                                auto_save.maybe_save(checkpoint_state)
                                
                            except Exception as e:
                                print(f"  [*] Error in population {pop_num}: {str(e)}")
                                generation_policies.append({
                                    'code': '',
                                    'reward': -float('inf'),
                                    'pop_num': pop_num
                                })
                    
                    generation_policies.sort(key=lambda x: x.get('pop_num', float('inf')))
                else:
                    # SEQUENTIAL EXECUTION
                    
                    # FIX: When ELITISM=False, generate variations for slots 0-(ELITISM_COUNT-1)
                    if not config.ELITISM_ENABLED and config.ELITISM_COUNT > 0:
                        for i in range(config.ELITISM_COUNT):
                            pop_num = i
                            print(f"\n  [*] Normal mutation slot {pop_num} (ELITISM=False)", flush=True)
                            try:
                                base_policy = self._select_best_policy(prev_gen)
                                varied_code = self.llm.generate_variation(
                                    base_policy['code'],
                                    self.env_info,
                                    gen_num=gen_num,
                                    pop_num=pop_num,
                                    parent_reward=base_policy.get('reward')
                                )
                                best_code, best_reward = self.evolve_single_policy(varied_code, gen_num, pop_num)
                                
                                # Update global best if this is better
                                if best_reward > self.best_reward_ever:
                                    self.best_reward_ever = best_reward
                                    self.best_policy_ever = best_code
                                    self.best_policy_info = {'generation': gen_num, 'population': pop_num}
                                    print(f"    [GLOBAL BEST] New best reward ever: {best_reward:.2f} (Gen {gen_num}, Pop {pop_num})", flush=True)
                                
                                generation_policies.append({
                                    'code': best_code,
                                    'reward': best_reward,
                                    'pop_num': pop_num
                                })
                                
                                # CHECKPOINT: Save progress if enough time has passed
                                checkpoint_state = {
                                    'generation': gen_num,
                                    'population_idx': pop_num,
                                    'iteration': 0,
                                    'all_generations': all_generations + [generation_policies],
                                    'elite_policies': elite_policies if config.ELITISM_ENABLED else []
                                }
                                auto_save.maybe_save(checkpoint_state)
                                
                            except Exception as e:
                                print(f"  [*] Error in normal mutation {pop_num}: {str(e)}")
                                generation_policies.append({
                                    'code': '',
                                    'reward': -float('inf'),
                                    'pop_num': pop_num
                                })
                    
                    # Aggressive mutations
                    for i in range(aggressive_count):
                        pop_num = config.ELITISM_COUNT + i
                        print(f"\n  [*] Aggressive mutation slot {pop_num}", flush=True)
                        try:
                            base_policy = self._select_best_policy(prev_gen)
                            varied_code = self.llm.generate_aggressive_variation(
                                base_policy['code'], 
                                self.env_info,
                                gen_num=gen_num,
                                pop_num=pop_num
                            )
                            best_code, best_reward = self.evolve_single_policy(varied_code, gen_num, pop_num)
                            
                            # Update global best if this is better
                            if best_reward > self.best_reward_ever:
                                self.best_reward_ever = best_reward
                                self.best_policy_ever = best_code
                                self.best_policy_info = {'generation': gen_num, 'population': pop_num}
                                print(f"    [GLOBAL BEST] New best reward ever: {best_reward:.2f} (Gen {gen_num}, Pop {pop_num})", flush=True)
                            
                            generation_policies.append({
                                'code': best_code,
                                'reward': best_reward,
                                'pop_num': pop_num
                            })
                            
                            # CHECKPOINT: Save progress if enough time has passed
                            checkpoint_state = {
                                'generation': gen_num,
                                'population_idx': pop_num,
                                'iteration': 0,
                                'all_generations': all_generations + [generation_policies],
                                'elite_policies': elite_policies if config.ELITISM_ENABLED else []
                            }
                            auto_save.maybe_save(checkpoint_state)
                            
                        except Exception as e:
                            print(f"  [*] Error in aggressive mutation {pop_num}: {str(e)}")
                            generation_policies.append({
                                'code': '',
                                'reward': -float('inf'),
                                'pop_num': pop_num
                            })
                    
                    # Regular mutations
                    for i in range(regular_mutation_count):
                        pop_num = config.ELITISM_COUNT + aggressive_count + i
                        print(f"\n  Population {pop_num + 1}/{config.POPULATION_SIZE}", flush=True)
                        try:
                            base_policy = self._select_best_policy(prev_gen)
                            varied_code = self.llm.generate_variation(
                                base_policy['code'],
                                self.env_info,
                                gen_num=gen_num,
                                pop_num=pop_num,
                                parent_reward=base_policy.get('reward')
                            )
                            best_code, best_reward = self.evolve_single_policy(varied_code, gen_num, pop_num)
                            
                            # Update global best if this is better
                            if best_reward > self.best_reward_ever:
                                self.best_reward_ever = best_reward
                                self.best_policy_ever = best_code
                                self.best_policy_info = {'generation': gen_num, 'population': pop_num}
                                print(f"    [GLOBAL BEST] New best reward ever: {best_reward:.2f} (Gen {gen_num}, Pop {pop_num})", flush=True)
                            
                            generation_policies.append({
                                'code': best_code,
                                'reward': best_reward,
                                'pop_num': pop_num
                            })
                            
                            # CHECKPOINT: Save progress if enough time has passed
                            checkpoint_state = {
                                'generation': gen_num,
                                'population_idx': pop_num,
                                'iteration': 0,
                                'all_generations': all_generations + [generation_policies],
                                'elite_policies': elite_policies if config.ELITISM_ENABLED else []
                            }
                            auto_save.maybe_save(checkpoint_state)
                            
                        except Exception as e:
                            print(f"  [*] Error in population {pop_num}: {str(e)}")
                            generation_policies.append({
                                'code': '',
                                'reward': -float('inf'),
                                'pop_num': pop_num
                            })
            
            # Update elite policies for next generation
            if config.ELITISM_ENABLED:
                valid_policies = [p for p in generation_policies if p['reward'] > -float('inf')]
                if valid_policies:
                    elite_policies = sorted(valid_policies, key=lambda x: x['reward'], reverse=True)[:config.ELITISM_COUNT]
                    print(f"\n[*] Elite policies for next generation:", flush=True)
                    for idx, elite in enumerate(elite_policies):
                        print(f"  {idx + 1}. Reward: {elite['reward']:.2f}", flush=True)
            
            all_generations.append(generation_policies)
            self.logger.log_generation_end(gen_num)
            
            # CHECKPOINT: Auto-save progress after each generation
            checkpoint_state = {
                'generation': gen_num,
                'population_idx': len(generation_policies) - 1,
                'iteration': 0,
                'all_generations': all_generations,
                'elite_policies': elite_policies if config.ELITISM_ENABLED else [],
                # Global best tracking
                'best_reward_ever': self.best_reward_ever,
                'best_policy_ever': self.best_policy_ever,
                'best_policy_info': self.best_policy_info
            }
            # FORaa"A salvamento ao final de cada geraaa"aa"o (ignora intervalo)
            self.checkpoint_mgr.save_checkpoint(checkpoint_state)
            
            # Print generation summary
            rewards = [p['reward'] for p in generation_policies if p['reward'] > -float('inf')]
            if rewards:
                print(f"\n[*] Generation {gen_num + 1} Summary:", flush=True)
                print(f"  Mean Reward: {np.mean(rewards):.2f}", flush=True)
                print(f"  Max Reward: {np.max(rewards):.2f}", flush=True)
                print(f"  Min Reward: {np.min(rewards):.2f}", flush=True)
        
        print("\n" + "="*80, flush=True)
        print("EVOLUTION COMPLETE", flush=True)
        print("="*80, flush=True)
        
        self.logger.log_run_end()
        
        # CHECKPOINT: Clear checkpoint after successful completion (if configured)
        if config.CHECKPOINT_CLEAR_ON_SUCCESS:
            self.checkpoint_mgr.clear_checkpoint()
        else:
            print("\n[CHECKPOINT] Checkpoint preserved for inspection")
        
        return {
            'generations': all_generations,
            'final_matrix': self._build_final_matrix(all_generations)
        }
    
    def _select_best_policy(self, population: List[Dict]) -> Dict:
        """
        Select from BEST policies (weighted towards top performers)
        FIXED: Uses config.SELECTION_WEIGHT_EXPONENT instead of hardcoded 2
        
        Args:
            population: List of policies with rewards
            
        Returns:
            Selected policy
        """
        valid_policies = [p for p in population if p['reward'] > -float('inf')]
        
        if not valid_policies:
            return random.choice(population)
        
        sorted_policies = sorted(valid_policies, key=lambda x: x['reward'], reverse=True)
        top_half = sorted_policies[:max(1, len(sorted_policies) // 2)]
        
        # [*] FIXED: Use configurable exponent
        weights = [config.SELECTION_WEIGHT_EXPONENT ** (len(top_half) - i) for i in range(len(top_half))]
        total_weight = sum(weights)
        probabilities = [w / total_weight for w in weights]
        
        selected_idx = np.random.choice(len(top_half), p=probabilities)
        return top_half[selected_idx]
    
    def _roulette_wheel_selection(self, population: List[Dict]) -> Dict:
        """
        Select a policy using roulette wheel selection (LEGACY - not used anymore)
        """
        valid_policies = [p for p in population if p['reward'] > -float('inf')]
        
        if not valid_policies:
            return random.choice(population)
        
        min_reward = min(p['reward'] for p in valid_policies)
        if min_reward < 0:
            shifted_rewards = [p['reward'] - min_reward + 1 for p in valid_policies]
        else:
            shifted_rewards = [p['reward'] for p in valid_policies]
        
        total = sum(shifted_rewards)
        if total == 0:
            return random.choice(valid_policies)
        
        probabilities = [r / total for r in shifted_rewards]
        selected_idx = np.random.choice(len(valid_policies), p=probabilities)
        return valid_policies[selected_idx]
    
    def _build_final_matrix(self, all_generations: List[List[Dict]]) -> np.ndarray:
        """
        Build final matrix of best rewards for heatmap
        FIXED: Handles variable population sizes
        
        Args:
            all_generations: List of all generation data
            
        Returns:
            Numpy array of shape (NUM_GENERATIONS, max_population_size)
        """
        #  Find the actual maximum population size across all generations
        max_pop_size = max(len(gen) for gen in all_generations) if all_generations else config.POPULATION_SIZE
        
        # Create matrix with actual size
        matrix = np.full((len(all_generations), max_pop_size), -float('inf'))
        
        for gen_idx, generation in enumerate(all_generations):
            for pop_idx, policy in enumerate(generation):
                if pop_idx < max_pop_size:  # Safety check
                    if policy is not None:
                        matrix[gen_idx, pop_idx] = policy['reward']
        
        return matrix