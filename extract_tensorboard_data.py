import os
import glob
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

def extract_f1_scores(log_dir):
    """Extract F1 scores from TensorBoard logs"""
    print(f"Searching for TensorBoard logs in: {log_dir}")
    
    # Find all event files
    event_files = glob.glob(os.path.join(log_dir, "**/events.out.tfevents.*"), recursive=True)
    
    for event_file in event_files:
        try:
            print(f"\nProcessing: {event_file}")
            ea = EventAccumulator(os.path.dirname(event_file))
            ea.Reload()
            
            # Get all scalar tags
            scalar_tags = ea.Tags()['scalars']
            print(f"Available metrics: {scalar_tags}")
            
            # Look for F1 scores
            f1_tags = [tag for tag in scalar_tags if 'f1' in tag.lower()]
            if f1_tags:
                print(f"F1 score tags found: {f1_tags}")
                for tag in f1_tags:
                    events = ea.Scalars(tag)
                    if events:
                        print(f"\n{tag}:")
                        for event in events[-5:]:  # Show last 5 values
                            print(f"  Step {event.step}: {event.value:.4f}")
                        print(f"  Final {tag}: {events[-1].value:.4f}")
            
            # Also check for validation loss
            val_tags = [tag for tag in scalar_tags if 'validation' in tag.lower() or 'dev' in tag.lower()]
            if val_tags:
                print(f"Validation metrics found: {val_tags}")
                
        except Exception as e:
            print(f"Error processing {event_file}: {e}")

if __name__ == "__main__":
    # Check all log directories including the new one
    log_dirs = [
        "D:/sf2025/logs",
        "D:/sf2025/logs.2025-03-24",
        "D:/sf2025/logs.2025-03-06"
    ]
    
    for log_dir in log_dirs:
        if os.path.exists(log_dir):
            extract_f1_scores(log_dir)
        else:
            print(f"Log directory not found: {log_dir}") 