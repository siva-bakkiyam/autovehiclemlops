# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""
Registers the best-trained ML model from the sweep job.
"""

import argparse
from pathlib import Path
import mlflow
import os 
import json

def parse_args():
    '''Parse input arguments'''

    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, help='Name under which model will be registered')  # Hint: Specify the type for model_name (str)
    parser.add_argument('--model_path', type=str, help='Model directory')  # Hint: Specify the type for model_path (str)
    parser.add_argument("--model_info_output_path", type=str, help="Path to write model info JSON")  # Hint: Specify the type for model_info_output_path (str)
    args, _ = parser.parse_known_args()
    print(f'Arguments: {args}')

    return args

def main(args):
    '''Loads the best-trained model from the sweep job and registers it'''

    print("Registering ", args.model_name)


    # -----------  WRITE YOR CODE HERE -----------
    
    # Step 1: Load the model
    model = mlflow.sklearn.load_model(args.model_path)

    # Step 2: Log the model to MLflow
    mlflow.sklearn.log_model(model, artifact_path="model", registered_model_name=args.model_name)

    # Step 3: Get model URI and version
    model_uri = f"runs:/{mlflow.active_run().info.run_id}/model"
    client = mlflow.tracking.MlflowClient()
    latest_version = client.get_latest_versions(args.model_name, stages=["None"])[0].version

    # Step 4: Write model info to JSON
    model_info = {
        "model_name": args.model_name,
        "model_uri": model_uri,
        "model_version": latest_version
    }

    Path(args.model_info_output_path).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(args.model_info_output_path, "model_info.json"), "w") as f:
        json.dump(model_info, f)


if __name__ == "__main__":
    
    mlflow.start_run()
    
    # Parse Arguments
    args = parse_args()
    
    lines = [
        f"Model name: {args.model_name}",
        f"Model path: {args.model_path}",
        f"Model info output path: {args.model_info_output_path}"
    ]

    for line in lines:
        print(line)

    main(args)

    mlflow.end_run()
