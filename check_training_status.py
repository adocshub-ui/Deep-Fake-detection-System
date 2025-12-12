"""
Quick Training Status Checker
Shows current training status immediately
"""

import os
import time
import subprocess
from pathlib import Path
from datetime import datetime

def get_model_files():
    """Get all model files and their timestamps"""
    model_dir = Path('models')
    if not model_dir.exists():
        return []
    
    models = []
    for model_file in model_dir.glob('*.pt'):
        stat = model_file.stat()
        models.append({
            'name': model_file.name,
            'size_mb': round(stat.st_size / (1024 * 1024), 2),
            'modified': datetime.fromtimestamp(stat.st_mtime),
            'age_seconds': time.time() - stat.st_mtime
        })
    
    return sorted(models, key=lambda x: x['modified'], reverse=True)

def format_time(seconds):
    """Format seconds into readable time"""
    if seconds < 60:
        return f"{int(seconds)}s"
    elif seconds < 3600:
        return f"{int(seconds // 60)}m {int(seconds % 60)}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"

def format_size(size_mb):
    """Format size in MB"""
    if size_mb < 1024:
        return f"{size_mb:.2f} MB"
    else:
        return f"{size_mb / 1024:.2f} GB"

def check_processes():
    """Check if training processes are running"""
    try:
        result = subprocess.run(
            ['powershell', '-Command', 
             'Get-Process python -ErrorAction SilentlyContinue | Select-Object Id, @{Name="CPU";Expression={$_.CPU}}'],
            capture_output=True,
            text=True,
            timeout=5
        )
        return result.stdout
    except:
        return "Could not check processes"

def main():
    print("=" * 80)
    print("🚀 TRAINING STATUS CHECK")
    print("=" * 80)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Check model files
    models = get_model_files()
    
    print("📊 MODEL FILES:")
    print("-" * 80)
    if models:
        for model in models:
            age_str = format_time(model['age_seconds'])
            if model['age_seconds'] < 60:
                status = "🔥 ACTIVE"
            elif model['age_seconds'] < 300:
                status = "⏸️  RECENT"
            else:
                status = "✅ COMPLETE"
            
            print(f"{status} {model['name']}")
            print(f"   Size: {format_size(model['size_mb'])}")
            print(f"   Last Updated: {age_str} ago ({model['modified'].strftime('%Y-%m-%d %H:%M:%S')})")
            print()
    else:
        print("  ⏳ No model files found")
        print("     Training may be starting up or not running\n")
    
    # Check processes
    print("🖥️  RUNNING PROCESSES:")
    print("-" * 80)
    process_info = check_processes()
    if "python" in process_info.lower():
        print("✅ Python processes detected (training may be running)")
        print("\n   Run this for detailed process info:")
        print("   Get-Process python | Select-Object Id, @{Name='CPU';Expression={$_.CPU}}, @{Name='Memory(MB)';Expression={[math]::Round($_.WorkingSet64/1MB,2)}}")
    else:
        print("⚠️  No Python processes detected")
    
    print("\n" + "=" * 80)
    print("💡 TIP: Run 'python monitor_training_simple.py' for live updates")
    print("=" * 80)

if __name__ == '__main__':
    main()

