"""
HTML Report Generator - COMPLETE VERSION
Generates full HTML report with all content and styling
"""

import os
import json
import base64
from datetime import datetime
from typing import Dict, List
import numpy as np


class HTMLReportGenerator:
    def __init__(self, run_name: str, log_dir: str = None, report_dir: str = None):
        """Initialize HTML Report Generator"""
        self.run_name = run_name
        
        if log_dir is None or report_dir is None:
            raise ValueError("log_dir and report_dir are required!")
        
        self.log_dir = log_dir
        self.report_dir = report_dir
        
        run_dir = os.path.dirname(log_dir)
        self.video_dir = os.path.join(run_dir, 'videos')
        self.prompts_dir = os.path.join(run_dir, 'prompts')
        
        self.log_data = self._load_log_data()
        self.stats = self._calculate_statistics()
        
    def _load_log_data(self) -> Dict:
        """Load evolution log JSON"""
        log_file = os.path.join(self.log_dir, 'evolution_log.json')
        
        if not os.path.exists(log_file):
            raise FileNotFoundError(f"Log file not found: {log_file}")
        
        with open(log_file, 'r') as f:
            return json.load(f)
    
    def _image_to_base64(self, image_path: str) -> str:
        """Convert image to base64"""
        try:
            if not os.path.exists(image_path):
                print(f"  Image not found: {image_path}")
                return ""
            with open(image_path, 'rb') as f:
                data = base64.b64encode(f.read()).decode('utf-8')
                print(f" Loaded image: {os.path.basename(image_path)} ({len(data)} bytes)")
                return data
        except Exception as e:
            print(f"âŒ Error loading image {image_path}: {e}")
            return ""
    
    def _calculate_statistics(self) -> Dict:
        """Calculate comprehensive statistics"""
        stats = {
            'total_policies': 0,
            'total_iterations': 0,
            'best_reward': -float('inf'),
            'worst_reward': float('inf'),
            'mean_reward': 0,
            'generations': []
        }
        
        all_rewards = []
        
        for gen_idx, gen in enumerate(self.log_data['generations']):
            gen_rewards = []
            gen_iterations = 0
            
            for pop in (gen['populations'] or []):
                if pop is None: continue
                if pop is None:
                    continue
                stats['total_policies'] += 1
                
                if 'iterations' in pop:
                    gen_iterations += len(pop['iterations'])
                    
                    for iteration in pop['iterations']:
                        if iteration['results']:
                            reward = iteration['results']['avg']
                            gen_rewards.append(reward)
                            all_rewards.append(reward)
                            
                            if reward > stats['best_reward']:
                                stats['best_reward'] = reward
                            if reward < stats['worst_reward']:
                                stats['worst_reward'] = reward
            
            stats['total_iterations'] += gen_iterations
            
            gen_stats = {
                'number': gen_idx,
                'mean': np.mean(gen_rewards) if gen_rewards else 0,
                'max': np.max(gen_rewards) if gen_rewards else 0,
                'min': np.min(gen_rewards) if gen_rewards else 0,
                'std': np.std(gen_rewards) if gen_rewards else 0,
                'iterations': gen_iterations
            }
            stats['generations'].append(gen_stats)
        
        stats['mean_reward'] = np.mean(all_rewards) if all_rewards else 0
        
        return stats
    
    def _extract_metadata(self) -> Dict:
        """Extract metadata from run"""
        parts = self.run_name.split('_')
        
        metadata = {
            'environment': parts[0] if len(parts) > 0 else 'Unknown',
            'llm_provider': parts[1].upper() if len(parts) > 1 else 'Unknown',
            'llm_model': parts[2] if len(parts) > 2 else 'Unknown',
            'population_size': len(self.log_data['generations'][0]['populations']) if self.log_data['generations'] else 0,
            'num_generations': len(self.log_data['generations'])
        }
        
        return metadata
    
    def _count_files(self, directory: str, extension: str = None) -> int:
        """Count files in directory"""
        try:
            if not os.path.exists(directory):
                return 0
            files = os.listdir(directory)
            if extension:
                files = [f for f in files if f.endswith(extension)]
            return len(files)
        except:
            return 0

    def generate_html(self, output_file: str = None) -> str:
        """Generate complete HTML report"""
        if output_file is None:
            output_file = os.path.join(self.report_dir, 'EXPERIMENT_REPORT.html')
        
        print("\n" + "="*80)
        print("LOADING IMAGES FOR HTML REPORT")
        print("="*80)
        print(f"Report directory: {self.report_dir}")
        print(f"Looking for images...")
        
        # Load images with debug
        heatmap_path = os.path.join(self.report_dir, 'heatmap_final_matrix.png')
        evolution_path = os.path.join(self.report_dir, 'evolution_curves.png')
        violin_path = os.path.join(self.report_dir, 'distribution_violin.png')
        boxplot_path = os.path.join(self.report_dir, 'comparison_boxplot.png')
        convergence_path = os.path.join(self.report_dir, 'convergence_analysis.png')
        trajectories_path = os.path.join(self.report_dir, 'generation_trajectories.png')
        
        heatmap_b64 = self._image_to_base64(heatmap_path)
        evolution_b64 = self._image_to_base64(evolution_path)
        violin_b64 = self._image_to_base64(violin_path)
        boxplot_b64 = self._image_to_base64(boxplot_path)
        convergence_b64 = self._image_to_base64(convergence_path)
        trajectories_b64 = self._image_to_base64(trajectories_path)
        
        # Count loaded images
        images_loaded = sum([
            bool(heatmap_b64),
            bool(evolution_b64),
            bool(violin_b64),
            bool(boxplot_b64),
            bool(convergence_b64),
            bool(trajectories_b64)
        ])
        
        print(f"\n Loaded {images_loaded}/6 images successfully")
        print("="*80 + "\n")
        
        # Count files
        video_count = self._count_files(self.video_dir, '.mp4')
        keyframe_count = self._count_files(self.video_dir, '.png')
        prompt_count = self._count_files(self.prompts_dir)
        
        # Metadata
        metadata = self._extract_metadata()
        
        # Calculate improvement
        if self.stats['generations'][0]['mean'] != 0:
            improvement_pct = ((self.stats['best_reward'] - self.stats['generations'][0]['mean']) / 
                             abs(self.stats['generations'][0]['mean']) * 100)
        else:
            improvement_pct = 0
        
        # Generate timeline HTML
        timeline_html = ""
        for gen_stats in self.stats['generations']:
            gen_num = gen_stats['number']
            timeline_html += f"""
                <div class="timeline-item">
                    <h4>Generation {gen_num}</h4>
                    <div class="stats">
                        <div class="stat"><strong>Mean:</strong> {gen_stats['mean']:.2f}</div>
                        <div class="stat"><strong>Best:</strong> {gen_stats['max']:.2f}</div>
                        <div class="stat"><strong>Worst:</strong> {gen_stats['min']:.2f}</div>
                        <div class="stat"><strong>Std:</strong> {gen_stats['std']:.2f}</div>
                    </div>
                </div>"""
        
        # Full HTML
        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Experiment Report - {self.run_name}</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            line-height: 1.6;
        }}
        
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }}
        
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }}
        
        .header h1 {{
            font-size: 2.5em;
            margin-bottom: 10px;
        }}
        
        .subtitle {{
            font-size: 1.2em;
            opacity: 0.9;
            margin-bottom: 20px;
        }}
        
        .run-name {{
            background: rgba(255,255,255,0.2);
            padding: 10px 20px;
            border-radius: 25px;
            display: inline-block;
            margin-top: 15px;
            font-family: monospace;
            font-size: 0.9em;
        }}
        
        .status-badge {{
            display: inline-block;
            background: #10b981;
            color: white;
            padding: 8px 20px;
            border-radius: 20px;
            margin-top: 15px;
            font-weight: bold;
        }}
        
        .content {{
            padding: 40px;
        }}
        
        .section {{
            margin-bottom: 50px;
        }}
        
        .section h2 {{
            color: #667eea;
            border-bottom: 3px solid #667eea;
            padding-bottom: 10px;
            margin-bottom: 25px;
            font-size: 1.8em;
        }}
        
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        
        .metric-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 25px;
            border-radius: 10px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
            text-align: center;
        }}
        
        .metric-value {{
            font-size: 2.5em;
            font-weight: bold;
            margin: 10px 0;
        }}
        
        .metric-label {{
            font-size: 0.9em;
            opacity: 0.9;
        }}
        
        .chart-container {{
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 30px;
        }}
        
        .chart-container h3 {{
            color: #333;
            margin-bottom: 15px;
        }}
        
        .chart-container img {{
            width: 100%;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        
        .timeline {{
            position: relative;
            padding-left: 40px;
        }}
        
        .timeline::before {{
            content: '';
            position: absolute;
            left: 20px;
            top: 0;
            bottom: 0;
            width: 3px;
            background: linear-gradient(to bottom, #667eea, #764ba2);
        }}
        
        .timeline-item {{
            background: white;
            border: 2px solid #e5e7eb;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
            position: relative;
        }}
        
        .timeline-item::before {{
            content: '';
            position: absolute;
            left: -28px;
            top: 25px;
            width: 15px;
            height: 15px;
            border-radius: 50%;
            background: #667eea;
            border: 3px solid white;
        }}
        
        .timeline-item h4 {{
            color: #667eea;
            margin-bottom: 15px;
        }}
        
        .stats {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
            gap: 10px;
        }}
        
        .stat {{
            background: #f8f9fa;
            padding: 10px;
            border-radius: 5px;
            text-align: center;
        }}
        
        .config-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
        }}
        
        .config-card {{
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            border-left: 4px solid #667eea;
        }}
        
        .config-card h3 {{
            color: #667eea;
            margin-bottom: 15px;
        }}
        
        .config-item {{
            padding: 8px 0;
            border-bottom: 1px solid #e5e7eb;
        }}
        
        .config-item:last-child {{
            border-bottom: none;
        }}
        
        .key {{
            color: #6b7280;
            font-weight: 500;
        }}
        
        .val {{
            color: #111827;
            font-weight: bold;
            float: right;
        }}
        
        .footer {{
            background: #f8f9fa;
            padding: 30px 40px;
            text-align: center;
            color: #6b7280;
            border-top: 3px solid #667eea;
        }}
        
        .footer p {{
            margin: 5px 0;
        }}
        
        @media print {{
            body {{
                background: white;
                padding: 0;
            }}
            
            .container {{
                box-shadow: none;
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1> LLM-Based Policy Evolution</h1>
            <p class="subtitle">Evolutionary Algorithm with Large Language Models for Reinforcement Learning</p>
            <div class="run-name"> {self.run_name}</div>
            <div class="status-badge"> Experiment Completed</div>
        </div>
        
        <div class="content">
            <!-- KEY METRICS -->
            <div class="section">
                <h2> Key Performance Metrics</h2>
                <div class="metrics-grid">
                    <div class="metric-card">
                        <div class="metric-label">Best Reward</div>
                        <div class="metric-value">{self.stats['best_reward']:.1f}</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-label">Mean Reward</div>
                        <div class="metric-value">{self.stats['mean_reward']:.1f}</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-label">Improvement</div>
                        <div class="metric-value">{improvement_pct:+.1f}%</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-label">Total Policies</div>
                        <div class="metric-value">{self.stats['total_policies']}</div>
                    </div>
                </div>
            </div>
            
            <!-- VISUALIZATIONS -->
            <div class="section">
                <h2> Evolution Analysis</h2>
                
                {f'<div class="chart-container"><h3>Final Reward Matrix</h3><img src="data:image/png;base64,{heatmap_b64}" alt="Heatmap"></div>' if heatmap_b64 else ''}
                
                {f'<div class="chart-container"><h3>Evolution Curves</h3><img src="data:image/png;base64,{evolution_b64}" alt="Evolution"></div>' if evolution_b64 else ''}
                
                {f'<div class="chart-container"><h3>Reward Distribution</h3><img src="data:image/png;base64,{violin_b64}" alt="Violin Plot"></div>' if violin_b64 else ''}
                
                {f'<div class="chart-container"><h3>Generation Comparison</h3><img src="data:image/png;base64,{boxplot_b64}" alt="Box Plot"></div>' if boxplot_b64 else ''}
                
                {f'<div class="chart-container"><h3>Convergence Analysis</h3><img src="data:image/png;base64,{convergence_b64}" alt="Convergence"></div>' if convergence_b64 else ''}
                
                {f'<div class="chart-container"><h3>Generation Trajectories</h3><img src="data:image/png;base64,{trajectories_b64}" alt="Trajectories"></div>' if trajectories_b64 else ''}
            </div>
            
            <!-- TIMELINE -->
            <div class="section">
                <h2> Evolution Timeline</h2>
                <div class="timeline">
                    {timeline_html}
                </div>
            </div>
            
            <!-- CONFIGURATION -->
            <div class="section">
                <h2> Experiment Configuration</h2>
                <div class="config-grid">
                    <div class="config-card">
                        <h3> Environment</h3>
                        <div class="config-item">
                            <span class="key">Name:</span>
                            <span class="val">{metadata['environment']}</span>
                        </div>
                    </div>
                    
                    <div class="config-card">
                        <h3> LLM Configuration</h3>
                        <div class="config-item">
                            <span class="key">Provider:</span>
                            <span class="val">{metadata['llm_provider']}</span>
                        </div>
                        <div class="config-item">
                            <span class="key">Model:</span>
                            <span class="val">{metadata['llm_model']}</span>
                        </div>
                    </div>
                    
                    <div class="config-card">
                        <h3> Evolution Parameters</h3>
                        <div class="config-item">
                            <span class="key">Generations:</span>
                            <span class="val">{metadata['num_generations']}</span>
                        </div>
                        <div class="config-item">
                            <span class="key">Population Size:</span>
                            <span class="val">{metadata['population_size']}</span>
                        </div>
                    </div>
                    
                    <div class="config-card">
                        <h3> Output Files</h3>
                        <div class="config-item">
                            <span class="key">Videos:</span>
                            <span class="val">{video_count}</span>
                        </div>
                        <div class="config-item">
                            <span class="key">Keyframes:</span>
                            <span class="val">{keyframe_count}</span>
                        </div>
                        <div class="config-item">
                            <span class="key">Prompts:</span>
                            <span class="val">{prompt_count}</span>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        
        <div class="footer">
            <p><strong> LLM-Based Policy Evolution System</strong></p>
            <p>Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p>Master's Thesis Research Project</p>
        </div>
    </div>
</body>
</html>"""
        
        # Write HTML
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"\n HTML Report generated successfully!")
        print(f" Location: {output_file}")
        print(f" Open in browser to view")
        
        return output_file