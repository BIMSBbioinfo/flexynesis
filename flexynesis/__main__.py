import argparse
import glob
import os
import sys
import time
import warnings

from . import __version__

os.environ["OMP_NUM_THREADS"] = "1"


def print_test_installation():
    print("Test Installation:")
    print("  # Download and extract test dataset")
    print(
        "  curl -L -o dataset1.tgz "
        "https://bimsbstatic.mdc-berlin.de/akalin/buyar/"
        "flexynesis-benchmark-datasets/dataset1.tgz"
    )
    print("  tar -xzvf dataset1.tgz")
    print()
    print("  # Test the installation (should finish within a minute on a typical CPU)")
    print(
        "  flexynesis --data_path dataset1 --model_class DirectPred "
        "--target_variables Erlotinib --hpo_iter 1 "
        "--features_top_percentile 5 --data_types gex,cnv"
    )


def print_help():
    print(
        "usage: flexynesis [-h] --data_path DATA_PATH --model_class "
        "{DirectPred,supervised_vae,MultiTripletNetwork,CrossModalPred,GNN,"
        "RandomForest,SVM,XGBoost,RandomSurvivalForest} --data_types "
        "DATA_TYPES"
    )
    print()
    print("Flexynesis model training interface")
    print()
    print("options:")
    print("  -h, --help            show complete help with all options")
    print("  --data_path DATA_PATH")
    print(
        "                        (Required) Path to the folder with train/test data files"
    )
    print(
        "  --model_class {DirectPred,supervised_vae,MultiTripletNetwork,"
        "CrossModalPred,GNN,RandomForest,SVM,XGBoost,RandomSurvivalForest}"
    )
    print("                        (Required) The kind of model class to instantiate")
    print("  --data_types DATA_TYPES")
    print(
        "                        (Required) Which omic data matrices to work on, "
        "comma-separated: e.g. 'gex,cnv'"
    )
    print(
        "  --hpo_iter HPO_ITER   Number of iterations for hyperparameter "
        "optimisation (default: 100)"
    )
    print("  --device {auto,cuda,mps,cpu}")
    print(
        "                        Device type: 'auto' (automatic detection), 'cuda' "
        "(NVIDIA GPU), 'mps' (Apple Silicon), 'cpu' (default: auto)"
    )
    print(
        "  --use_gpu             (Optional) DEPRECATED: Use --device instead. If "
        "set, attempts to use CUDA/GPU if available."
    )
    print()
    print_test_installation()
    print()
    print(
        "  See the documentation for more details at "
        "https://bimsbstatic.mdc-berlin.de/akalin/buyar/flexynesis/site/getting_started/."
    )


def print_full_help():
    print(
        "usage: flexynesis [-h] --data_path DATA_PATH --model_class "
        "{DirectPred,supervised_vae,MultiTripletNetwork,CrossModalPred,GNN,"
        "RandomForest,SVM,XGBoost,RandomSurvivalForest} "
        "[--gnn_conv_type {GC,GCN,SAGE}] [--disable_edge_weighting] [--target_variables TARGET_VARIABLES] "
        "[--covariates COVARIATES] [--surv_event_var SURV_EVENT_VAR] "
        "[--surv_time_var SURV_TIME_VAR] [--config_path CONFIG_PATH] "
        "[--fusion_type {early,intermediate}] [--hpo_iter HPO_ITER] "
        "[--finetuning_samples FINETUNING_SAMPLES] "
        "[--variance_threshold VARIANCE_THRESHOLD] "
        "[--correlation_threshold CORRELATION_THRESHOLD] "
        "[--restrict_to_features RESTRICT_TO_FEATURES] [--subsample SUBSAMPLE] "
        "[--features_min FEATURES_MIN] [--features_top_percentile "
        "FEATURES_TOP_PERCENTILE] --data_types DATA_TYPES [--input_layers "
        "INPUT_LAYERS] [--output_layers OUTPUT_LAYERS] [--outdir OUTDIR] "
        "[--prefix PREFIX] [--log_transform {True,False}] "
        "[--early_stop_patience EARLY_STOP_PATIENCE] [--hpo_patience "
        "HPO_PATIENCE] [--val_size VAL_SIZE] [--use_cv] "
        "[--use_loss_weighting {True,False}] "
        "[--evaluate_baseline_performance] [--print_decoded] "
        "[--threads THREADS] "
        "[--num_workers NUM_WORKERS] [--device {auto,cuda,mps,cpu}] [--use_gpu] "
        "[--feature_importance_method {IntegratedGradients,GradientShap,Both}] "
        "[--disable_marker_finding] [--string_organism STRING_ORGANISM] "
        "[--string_node_name {gene_name,gene_id}] [--user_graph USER_GRAPH] "
        "[--safetensors]"
    )
    print()
    print("Flexynesis model training interface")
    print()
    print("options:")

    # --- NEW: inference-only flags (keep in full help) ---
    print("  --pretrained_model PRETRAINED_MODEL")
    print(
        "                        Use a saved .pth/.safetensors model for inference "
        "(skip training)"
    )
    print("  --artifacts ARTIFACTS")
    print("                        Path to training-time artifacts .joblib or .json")
    print("  --data_path_test DATA_PATH_TEST")
    print("                        Folder with test-only dataset for inference")
    print("  --join_key JOIN_KEY   Column name in 'clin.csv' for sample IDs")

    # --- existing flags (keep full list) ---
    print("  -h, --help            show this help message and exit")
    print("  --data_path DATA_PATH")
    print(
        "                        (Required) Path to the folder with train/test data files"
    )
    print(
        "  --model_class {DirectPred,supervised_vae,MultiTripletNetwork,"
        "CrossModalPred,GNN,RandomForest,SVM,XGBoost,RandomSurvivalForest}"
    )
    print("                        (Required) The kind of model class to instantiate")
    print("  --gnn_conv_type {GC,GCN,SAGE}")
    print(
        "                        If model_class is set to GNN, choose which graph "
        "convolution type to use"
    )
    print("  --gnn_readout "
          "{mean,sum,max,meanmax,attention,dim_attention,flatten}")
    print(
        "                        How the GNN reduces per-node embeddings to "
        "one vector per sample"
    )
    print(
        "                        Use the pooled node embeddings as the sample "
        "representation instead of projecting to latent_dim"
    )
    print("  --seed SEED")
    print("                        Random seed (default 42)")
    print("  --disable_edge_weighting")
    print(
        "                        Ignore the network's edge scores; weighting is "
        "on by default"
    )
    print("  --target_variables TARGET_VARIABLES")
    print(
        "                        (Optional if survival variables are not set to "
        "None). Which variables in 'clin.csv' to use for predictions, "
        "comma-separated if multiple"
    )
    print("  --covariates COVARIATES")
    print(
        "                        Which variables in 'clin.csv' to be used as feature "
        "covariates, comma-separated if multiple"
    )
    print("  --surv_event_var SURV_EVENT_VAR")
    print(
        "                        Which column in 'clin.csv' to use as "
        "event/status indicator for survival modeling"
    )
    print("  --surv_time_var SURV_TIME_VAR")
    print(
        "                        Which column in 'clin.csv' to use as time/duration "
        "indicator for survival modeling"
    )
    print("  --config_path CONFIG_PATH")
    print(
        "                        Optional path to an external hyperparameter "
        "configuration file in YAML format."
    )
    print("  --fusion_type {early,intermediate}")
    print(
        "                        How to fuse the omics layers (default: intermediate)"
    )
    print(
        "  --hpo_iter HPO_ITER   Number of iterations for hyperparameter optimisation (default: 100)"
    )
    print("  --finetuning_samples FINETUNING_SAMPLES")
    print(
        "                        Number of samples from the test dataset to use "
        "for fine-tuning the model. Set to 0 to disable fine-tuning "
        "(default: 0)"
    )
    print("  --variance_threshold VARIANCE_THRESHOLD")
    print(
        "                        Variance threshold (as percentile) to drop low "
        "variance features (default is 1; set to 0 for no variance filtering)"
    )
    print("  --correlation_threshold CORRELATION_THRESHOLD")
    print(
        "                        Correlation threshold to drop highly redundant "
        "features (default is 0.8; set to 1 for no redundancy filtering)"
    )
    print("  --restrict_to_features RESTRICT_TO_FEATURES")
    print(
        "                        Restrict the analysis to the list of features "
        "provided by the user (default is None)"
    )
    print("  --subsample SUBSAMPLE")
    print(
        "                        Downsample training set to randomly drawn N samples "
        "for training. Disabled when set to 0 (default: 0)"
    )
    print("  --features_min FEATURES_MIN")
    print(
        "                        Minimum number of features to retain after feature selection (default: 500)"
    )
    print("  --features_top_percentile FEATURES_TOP_PERCENTILE")
    print(
        "                        Top percentile features (among the features "
        "remaining after variance filtering and data cleanup) to retain after "
        "feature selection (default: 20)"
    )
    print("  --data_types DATA_TYPES")
    print(
        "                        (Required) Which omic data matrices to work on, comma-separated: e.g. 'gex,cnv'"
    )
    print("  --input_layers INPUT_LAYERS")
    print(
        "                        If model_class is set to CrossModalPred, choose "
        "which data types to use as input/encoded layers. Comma-separated if "
        "multiple"
    )
    print("  --output_layers OUTPUT_LAYERS")
    print(
        "                        If model_class is set to CrossModalPred, choose "
        "which data types to use as output/decoded layers. Comma-separated if "
        "multiple"
    )
    print(
        "  --outdir OUTDIR       Path to the output folder to save the model "
        "outputs (default: current working directory)"
    )
    print("  --prefix PREFIX       Job prefix to use for output files (default: 'job')")
    print("  --log_transform {True,False}")
    print(
        "                        whether to apply log-transformation to input "
        "data matrices (default: False)"
    )
    print("  --early_stop_patience EARLY_STOP_PATIENCE")
    print(
        "                        How many epochs to wait when no improvements in "
        "validation loss is observed (default 10; set to -1 to disable early "
        "stopping)"
    )
    print("  --hpo_patience HPO_PATIENCE")
    print(
        "                        How many hyperparameter optimisation iterations "
        "to wait for when no improvements are observed (default is 10; set to 0 "
        "to disable early stopping)"
    )
    print(
        "  --val_size VAL_SIZE   Proportion of training data to be used as "
        "validation split (default: 0.2)"
    )
    print(
        "  --use_cv              (Optional) If set, a 5-fold cross-validation "
        "training will be done. Otherwise, a single training on 80 percent of "
        "the dataset is done."
    )
    print("  --use_loss_weighting {True,False}")
    print(
        "                        whether to apply loss-balancing using uncertainty "
        "weights method (default: True)"
    )
    print("  --evaluate_baseline_performance")
    print(
        "                        whether to run Random Forest + SVMs to see the "
        "performance of off-the-shelf tools on the same dataset"
    )
    print("  --print_decoded")
    print(
        "                        supervised_vae/CrossModalPred: write the decoded "
        "(reconstructed) data matrices to csv files (can be large)"
    )
    print(
        "  --threads THREADS     (Optional) How many threads to use when using "
        "CPU (default is 4)"
    )
    print("  --num_workers NUM_WORKERS")
    print(
        "                        (Optional) How many workers to use for model "
        "training (default is 0)"
    )
    print("  --device {auto,cuda,mps,cpu}")
    print(
        "                        Device type: 'auto' (automatic detection), 'cuda' "
        "(NVIDIA GPU), 'mps' (Apple Silicon), 'cpu' (default: auto)"
    )
    print(
        "  --use_gpu             (Optional) DEPRECATED: Use --device instead. If "
        "set, attempts to use CUDA/GPU if available."
    )
    print("  --feature_importance_method {IntegratedGradients,GradientShap,Both}")
    print(
        "                        Choose feature importance score method "
        "(default: IntegratedGradients)"
    )
    print("  --disable_marker_finding")
    print(
        "                        (Optional) If set, marker discovery after model "
        "training is disabled."
    )
    print("  --string_organism STRING_ORGANISM")
    print("                        STRING DB organism id. (default: 9606)")
    print("  --string_node_name {gene_name,gene_id}")
    print("                        Type of node name. (default: gene_name)")
    print("  --user_graph USER_GRAPH")
    print(
        "                        Path to user-provided gene-gene interaction network file."
    )
    print("                        Must have at least 3 columns: GeneA, GeneB, Score.")
    print(
        "                        If provided, this will be used instead of STRING DB."
    )
    print("  --safetensors")
    print(
        "                        If set, the model will be saved in the "
        "SafeTensors format and the artifacts saved as JSON."
    )
    print("                        Default is False.")
    print()
    print_test_installation()
    print()
    print(
        "  See the documentation for more details at "
        "https://bimsbstatic.mdc-berlin.de/akalin/buyar/flexynesis/site/"
        "getting_started/."
    )


def main():
    """
    Parse command-line arguments and run the Flexynesis training/inference interface.

    This entry point configures argument parsing for training and evaluating PyTorch
    models (and baselines), including data paths, model selection, hyperparameters,
    and runtime options. It also supports a pure **inference mode** that skips training.

    Args:
      --data_path (str):
        Path to the folder with train/test data files. **Required** unless running
        in inference mode with `--data_path_test`.

      --model_class (str):
        Model class to instantiate. One of:
        ["DirectPred", "GNN", "supervised_vae", "MultiTripletNetwork",
         "CrossModalPred", "RandomForest", "SVM", "XGBoost", "RandomSurvivalForest"].
        **Required** for training.

      --gnn_conv_type (str):
        If `--model_class=GNN`, choose graph convolution: ["GC", "GCN", "SAGE"].

      --target_variables (str):
        Comma-separated target variables from `clin.csv`. Optional if survival
        variables are provided.

      --surv_event_var (str):
        Column in `clin.csv` used as event/status indicator (survival).

      --surv_time_var (str):
        Column in `clin.csv` used as time/duration indicator (survival).

      --config_path (str):
        Optional path to a YAML hyperparameter configuration file.

      --fusion_type (str):
        Omics fusion strategy: ["early", "intermediate"]. Default: `intermediate`.

      --hpo_iter (int):
        Number of hyperparameter optimization iterations. Default: `100`.

      --finetuning_samples (int | str):
        Number of test samples used for fine-tuning; `0` disables. Default: `0`.
        Or Path to a File that contains Sample_IDs inteded for  finetuning_samples

      --variance_threshold (float):
        Variance percentile threshold to drop low-variance features. Default: `1`.
        Set `0` to disable.

      --correlation_threshold (float):
        Correlation threshold to drop redundant features. Default: `0.8`.
        Set `1` to disable.

      --restrict_to_features (str):
        Path to a user-provided feature list to restrict analysis. Default: `None`.

      --subsample (int):
        Randomly downsample training to N samples; `0` disables. Default: `0`.

      --features_min (int):
        Minimum features to retain after selection. Default: `500`.

      --features_top_percentile (float):
        Keep top percentile (after filtering/cleanup). Default: `20`.

      --data_types (str):
        Comma-separated omics matrices to use (e.g., `gex,cnv`). **Required**.

      --input_layers (str):
        For `CrossModalPred`: input/encoded data types (comma-separated).

      --output_layers (str):
        For `CrossModalPred`: output/decoded data types (comma-separated).

      --outdir (str):
        Output directory. Default: current working directory.

      --prefix (str):
        Job prefix for output files. Default: `job`.

      --log_transform (str):
        Apply log-transform to input matrices: ["True", "False"]. Default: `False`.

      --early_stop_patience (int):
        Epochs to wait without val-loss improvement. Default: `10`. Use `-1` to disable.

      --hpo_patience (int):
        HPO iterations to wait without improvement. Default: `10`. Use `0` to disable.

      --use_cv (bool):
        If set, perform 5-fold cross-validation; otherwise train once on 80% split.

      --val_size (float):
        Fraction of training data used for validation. Default: `0.2`.

      --use_loss_weighting (str):
        Apply uncertainty-based loss balancing: ["True", "False"]. Default: `True`.

      --evaluate_baseline_performance (bool):
        Also train baselines (RandomForest, SVM) for comparison.

      --print_decoded (bool):
        For `supervised_vae` and `CrossModalPred`: write decoded data matrices
        to `<prefix>.{train,test}_decoded.<layer>.csv` (can be large).
        Reconstruction metrics (sample-/feature-wise correlation, MSE) are always
        written to `<prefix>.stats.csv`.

      --threads (int):
        CPU thread count. Default: `4`.

      --num_workers (int):
        Data-loading workers for training. Default: `0`.

      --use_gpu (bool):
        **Deprecated** — use `--device` instead.

      --device (str):
        Training device: ["auto", "cuda", "mps", "cpu"]. Default: `auto`.
        `auto` selects the best available device.

      --feature_importance_method (str):
        Feature importance method(s): ["IntegratedGradients", "GradientShap", "Both"].
        Default: `Both`.

      --disable_marker_finding (bool):
        Disable marker discovery post-training.

      --string_organism (int):
        STRING DB organism ID. Default: `9606`.

      --string_node_name (str):
        Node name type: ["gene_name", "gene_id"]. Default: `gene_name`.

      --user_graph (str):
        Path to user-provided gene-gene interaction network file.
        Must have at least 3 columns: GeneA, GeneB, Score.
        If provided, this will be used instead of STRING DB. Default: `None`.

      --safetensors (bool):
        Save the model in SafeTensors format. Default: `False`.

    Inference mode (skip training):

      To run *inference only*, provide **all three** of the following:

        --pretrained_model (str): Path to a saved model file (e.g., `model.pth` or `model.safetensors`).
        --artifacts (str): Path to the training artifacts bundle (e.g., `artifacts.joblib` or `artifacts.json`).
        --data_path_test (str): Folder containing test-only data.

      Optional:

        --join_key (str): Column in `clin.csv` used to join samples. Default: `JoinKey`.

      Behavior:
        When the three required arguments above are present, the CLI:

          1) skips training and hyperparameter search,
          2) loads the pretrained model and artifacts,
          3) performs inference on `--data_path_test`,
          4) writes predictions/metrics to `--outdir` with the chosen `--prefix`,
          5) exits.

    Examples:

      Train:

        ```
        flexynesis --data_path ./data --data_types gex,cnv --model_class DirectPred
        ```

      Inference only:

        ```
        flexynesis --pretrained_model ./outputs/best_model.pth --artifacts \
          ./outputs/artifacts.joblib --data_path_test ./data_test --outdir \
          ./predictions --prefix run1
        ```

    """

    # Early help (no heavy imports)
    if len(sys.argv) == 1:
        print_help()
        return
    if any(arg in ["-h", "--help"] for arg in sys.argv):
        print_full_help()
        return

    # ------------- Parser (lightweight) -------------
    parser = argparse.ArgumentParser(
        description="Flexynesis model training interface",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "-v", "--version", action="version", version=f"%(prog)s {__version__}"
    )
    # Existing core flags  (made not-required here; enforced conditionally below)
    parser.add_argument(
        "--data_path",
        type=str,
        required=False,
        help="Path to the folder with train/test data files",
    )
    parser.add_argument(
        "--model_class",
        type=str,
        required=False,
        choices=[
            "DirectPred",
            "supervised_vae",
            "MultiTripletNetwork",
            "CrossModalPred",
            "GNN",
            "RandomForest",
            "SVM",
            "XGBoost",
            "RandomSurvivalForest",
        ],
        help="The kind of model class to instantiate",
    )
    parser.add_argument(
        "--gnn_conv_type",
        type=str,
        choices=["GC", "GCN", "SAGE"],
        help="If model_class is set to GNN, choose which graph convolution type to use",
    )
    parser.add_argument(
        "--gnn_readout",
        type=str,
        choices=["mean", "sum", "max", "meanmax", "attention", "dim_attention",
                 "flatten"],
        default="dim_attention",
        help="How the GNN reduces per-node embeddings to one vector per "
        "sample. 'mean'/'sum'/'max'/'meanmax'/'attention' pool over the node "
        "axis, discarding which node carried a value. 'dim_attention' attends "
        "over each node's embedding dimensions instead, giving one value per "
        "node. 'flatten' concatenates every node's full embedding, which keeps "
        "the most node-level detail but scales with the node count",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed, for reproducible runs and for repeating a run "
        "across seeds to estimate its variability",
    )
    parser.add_argument(
        "--disable_edge_weighting",
        action="store_true",
        help="Ignore the network's edge scores and treat every edge as equal. "
        "Weighting is on by default: scores are normalised to [0, 1], where 0 "
        "means no connection, so a graph may list a gene with only zero-weight "
        "edges to keep it as an isolated node. A network with no score column "
        "is unweighted either way. Ignored by SAGE, which cannot use edge "
        "weights.",
    )
    parser.add_argument(
        "--target_variables",
        type=str,
        default=None,
        help="(Optional if survival variables are not set to None). Which variables "
        "in 'clin.csv' to use for predictions, comma-separated if multiple",
    )
    parser.add_argument(
        "--covariates",
        type=str,
        default=None,
        help="Which variables in 'clin.csv' to be used as feature covariates, "
        "comma-separated if multiple",
    )
    parser.add_argument(
        "--surv_event_var",
        type=str,
        default=None,
        help="Which column in 'clin.csv' to use as event/status indicator for "
        "survival modeling",
    )
    parser.add_argument(
        "--surv_time_var",
        type=str,
        default=None,
        help="Which column in 'clin.csv' to use as time/duration indicator for "
        "survival modeling",
    )
    parser.add_argument(
        "--config_path",
        type=str,
        default=None,
        help="Optional path to an external hyperparameter configuration file in "
        "YAML format.",
    )
    parser.add_argument(
        "--fusion_type",
        type=str,
        choices=["early", "intermediate"],
        default="intermediate",
        help="How to fuse the omics layers",
    )
    parser.add_argument(
        "--hpo_iter",
        type=int,
        default=100,
        help="Number of iterations for hyperparameter optimisation",
    )
    parser.add_argument(
        "--finetuning_samples",
        type=lambda x: int(x) if x.isdigit() else x,
        default=0,
        help="Number of samples from the test dataset to use for fine-tuning the "
        "model or Path to File with Sample IDs to use"
        "Set to 0 to disable fine-tuning",
    )
    parser.add_argument(
        "--variance_threshold",
        type=float,
        default=1,
        help="Variance threshold (as percentile) to drop low variance features "
        "(default is 1; set to 0 for no variance filtering)",
    )
    parser.add_argument(
        "--correlation_threshold",
        type=float,
        default=0.8,
        help="Correlation threshold to drop highly redundant features (default is "
        "0.8; set to 1 for no redundancy filtering)",
    )
    parser.add_argument(
        "--restrict_to_features",
        type=str,
        default=None,
        help="Restrict the analyis to the list of features provided by the user (default is None)",
    )
    parser.add_argument(
        "--subsample",
        type=int,
        default=0,
        help="Downsample training set to randomly drawn N samples for training. Disabled when set to 0",
    )
    parser.add_argument(
        "--features_min",
        type=int,
        default=500,
        help="Minimum number of features to retain after feature selection",
    )
    parser.add_argument(
        "--features_top_percentile",
        type=float,
        default=20,
        help="Top percentile features (among the features remaining after variance "
        "filtering and data cleanup) to retain after feature selection",
    )
    parser.add_argument(
        "--data_types",
        type=str,
        required=False,
        help="Which omic data matrices to work on, comma-separated: e.g. 'gex,cnv'",
    )
    parser.add_argument(
        "--input_layers",
        type=str,
        default=None,
        help="If model_class is set to CrossModalPred, choose which data types to "
        "use as input/encoded layers. Comma-separated if multiple",
    )
    parser.add_argument(
        "--output_layers",
        type=str,
        default=None,
        help="If model_class is set to CrossModalPred, choose which data types to "
        "use as output/decoded layers. Comma-separated if multiple",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=os.getcwd(),
        help="Path to the output folder to save the model outputs",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="job",
        help="Job prefix to use for output files",
    )
    parser.add_argument(
        "--log_transform",
        type=str,
        choices=["True", "False"],
        default="False",
        help="whether to apply log-transformation to input data matrices",
    )
    parser.add_argument(
        "--early_stop_patience",
        type=int,
        default=10,
        help="How many epochs to wait when no improvements in validation loss is "
        "observed (default 10; set to -1 to disable early stopping)",
    )
    parser.add_argument(
        "--hpo_patience",
        type=int,
        default=20,
        help="How many hyperparamater optimisation iterations to wait for when no "
        "improvements are observed (default is 10; set to 0 to disable early "
        "stopping)",
    )
    parser.add_argument(
        "--val_size",
        type=float,
        default=0.2,
        help="Proportion of training data to be used as validation split (default: 0.2)",
    )
    parser.add_argument(
        "--use_cv",
        action="store_true",
        help="(Optional) If set, the a 5-fold cross-validation training will be done. "
        "Otherwise, a single trainig on 80 percent of the dataset is done.",
    )
    parser.add_argument(
        "--use_loss_weighting",
        type=str,
        choices=["True", "False"],
        default="True",
        help="whether to apply loss-balancing using uncertainty weights method",
    )
    parser.add_argument(
        "--evaluate_baseline_performance",
        action="store_true",
        help="whether to run Random Forest + SVMs to see the performance of "
        "off-the-shelf tools on the same dataset",
    )
    parser.add_argument(
        "--print_decoded",
        action="store_true",
        help="supervised_vae/CrossModalPred: write the decoded (reconstructed) "
        "data matrices to csv files (can be large). Reconstruction metrics are "
        "always written to stats.csv",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="(Optional) How many threads to use when using CPU (default is 4)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="(Optional) How many workers to use for model training (default is 0)",
    )
    parser.add_argument(
        "--use_gpu",
        action="store_true",
        help="(Optional) DEPRECATED: Use --device instead. If set, attempts to use CUDA/GPU if available.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cuda", "mps", "cpu"],
        default="auto",
        help="Device type: 'auto' (automatic detection), 'cuda' (NVIDIA GPU), 'mps' (Apple Silicon), 'cpu'",
    )
    parser.add_argument(
        "--feature_importance_method",
        type=str,
        choices=["IntegratedGradients", "GradientShap", "Both"],
        default="IntegratedGradients",
        help="Choose feature importance score method",
    )
    parser.add_argument(
        "--disable_marker_finding",
        action="store_true",
        help="(Optional) If set, marker discovery after model training is disabled.",
    )
    # GNN args.
    parser.add_argument(
        "--string_organism",
        type=int,
        default=9606,
        help="STRING DB organism id.",
    )
    parser.add_argument(
        "--string_node_name",
        type=str,
        choices=["gene_name", "gene_id"],
        default="gene_name",
        help="Type of node name.",
    )
    parser.add_argument(
        "--user_graph",
        type=str,
        default=None,
        help="Path to user-provided gene-gene interaction network file. Must have "
        "at least 3 columns: GeneA, GeneB, Score. If provided, this will be "
        "used instead of STRING DB.",
    )
    # safetensors args
    parser.add_argument(
        "--safetensors",
        action="store_true",
        help="If set, use SafeTensors + JSON artifacts for save/load (training and "
        "inference). Default is False.",
    )
    # NEW: inference flags
    parser.add_argument(
        "--pretrained_model",
        type=str,
        default=None,
        help="Path to a saved model (.pth/.safetensors) to use for inference",
    )
    parser.add_argument(
        "--artifacts",
        type=str,
        default=None,
        help="Path to artifacts .joblib or .json saved during training",
    )
    parser.add_argument(
        "--data_path_test",
        type=str,
        default=None,
        help="Folder with test-only dataset for inference",
    )
    parser.add_argument(
        "--join_key",
        type=str,
        default="JoinKey",
        help="Column name in 'clin.csv' (test metadata) used to join sample IDs",
    )

    args = parser.parse_args()

    # main.py seeds at import time with the default; re-seed here so --seed
    # takes effect before any model or split is drawn.
    from lightning import seed_everything

    seed_everything(args.seed, workers=True)

    # --------- Conditional requirements & I/O prep (applies to both modes) ---------
    # Ensure outdir exists (works for training and inference)
    if not args.outdir:
        args.outdir = os.getcwd()
    os.makedirs(args.outdir, exist_ok=True)

    # Only require core training flags if NOT doing inference
    in_infer = bool(args.pretrained_model)
    if not in_infer:
        missing = [
            k
            for k in ("data_path", "model_class", "data_types")
            if not getattr(args, k, None)
        ]
        if missing:
            parser.error(
                "the following arguments are required in training mode: "
                + ", ".join(f"--{m}" for m in missing)
            )

    # ---------- Inference mode: early exit path ----------
    if args.pretrained_model and args.artifacts and args.data_path_test:
        import torch

        # quick existence checks
        if not os.path.exists(args.pretrained_model):
            raise FileNotFoundError(
                f"--pretrained_model not found: {args.pretrained_model}"
            )
        if not os.path.exists(args.artifacts):
            raise FileNotFoundError(f"--artifacts not found: {args.artifacts}")

        # In case of finetune. case sample ID file -> check the file exists
        if not isinstance(args.finetuning_samples, int) and not os.path.exists(
            args.finetuning_samples
        ):
            raise FileNotFoundError(f"--finetunesamples Not int and File not found: {args.finetuning_samples}")

        # Handle device selection for inference (same logic as training)
        if args.use_gpu:
            warnings.warn(
                "--use_gpu is deprecated. Use --device instead.",
                DeprecationWarning,
            )
            if args.device != "auto":
                device_preference = args.device
                print(
                    f"[WARN] Both --use_gpu and --device {args.device} specified. "
                    f"Using --device {args.device}."
                )
            else:
                # Let auto-detection find the best GPU device (CUDA or MPS)
                device_preference = "auto"
        else:
            device_preference = args.device

        # Get optimal device for inference
        device = torch.device("cpu")  # Force CPU in inference mode
        print("[INFO] Inference mode: forcing device to CPU")

        # Check model file content type
        from .inference import check_model_type

        model_format = check_model_type(args.pretrained_model)

        if args.safetensors and model_format != "safetensors":
            raise ValueError(
                f"[ERROR] The file {args.pretrained_model} is not a valid safetensors "
                f"file."
            )

        # Route to safetensors reconstruction or standard torch.load
        if model_format == "safetensors":
            from .inference import reconstruct_model

            # Derive config path from model basename
            model_base = os.path.splitext(args.pretrained_model)[0]
            config_path = model_base + "_config.json"
            if not os.path.exists(config_path):
                # Try alongside the safetensors file with standard naming
                base = args.pretrained_model.replace(".final_model.safetensors", "")
                config_path = base + ".final_model_config.json"
            if not os.path.exists(config_path):
                raise FileNotFoundError(
                    f"Cannot find config JSON for safetensors model. "
                    f"Expected: {config_path}"
                )
            model = reconstruct_model(
                safetensors_path=args.pretrained_model,
                config_path=config_path,
                artifacts_path=args.artifacts,
                device="cpu",
            )
        else:
            # Standard .pth load — robust across PyTorch versions
            try:
                model = torch.load(
                    args.pretrained_model,
                    map_location=device,
                    weights_only=False,
                )
            except TypeError:
                model = torch.load(args.pretrained_model, map_location=device)
            except Exception:
                try:
                    model = torch.load(
                        args.pretrained_model,
                        map_location=device,
                        weights_only=True,
                    )
                except TypeError:
                    model = torch.load(args.pretrained_model, map_location=device)

        # Extract model class name for metrics
        args.model_class = model.__class__.__name__
        if hasattr(model, "to"):
            model.to(device).eval()

        # Load test data using DataImporterInference
        from .data import DataImporterInference

        print("[INFO] Loading test data for inference...")
        importer = DataImporterInference(
            test_data_path=args.data_path_test,
            artifacts_path=args.artifacts,
            verbose=True,
        )
        test_dataset = importer.import_data()

        # Convert to GNN dataset if needed
        if args.model_class == "GNN":
            print("[INFO] Overlaying the dataset with network data from STRINGDB")
            from .data import STRING, MultiOmicDatasetNW

            # Get STRING organism from artifacts
            string_organism = importer.artifacts.get(
                "string_organism", 9606
            )  # default human
            string_node_name = importer.artifacts.get("string_node_name", "HGNC")
            # Load STRING network
            obj = STRING(
                os.path.join(args.data_path_test, "_".join(["processed", args.prefix])),
                string_organism,
                string_node_name,
            )
            # Get modality order from artifacts for consistent feature stacking
            modality_order = importer.artifacts.get(
                "original_modalities", importer.artifacts.get("data_types")
            )
            test_dataset = MultiOmicDatasetNW(
                test_dataset, obj.graph_df, modality_order=modality_order
            )
        train_dataset = None  # No training data in inference mode

        # Move dataset to same device as model
        if hasattr(test_dataset, "to_device"):
            test_dataset.to_device(device)
        print(f"[INFO] Test dataset loaded: {len(test_dataset.samples)} samples")

    # Import evaluation utilities needed in the shared evaluation section below
    import pandas as pd

    from .utils import evaluate_wrapper, get_predicted_labels

    # Continue to evaluation section (skip training)

    # ------------- Heavy imports only when training or in inference with evaluation ---
    if not (args.pretrained_model and args.artifacts and args.data_path_test):
        import json
        import tracemalloc

        import torch

        # data + utils
        from .data import STRING, DataImporter, MultiOmicDatasetNW
        from .main import HyperparameterTuning
        from .models.crossmodal_pred import CrossModalPred
        # models
        from .models.direct_pred import DirectPred
        from .models.gnn_early import GNN
        from .models.supervised_vae import supervised_vae
        from .models.triplet_encoder import MultiTripletNetwork
        from .utils import (evaluate_baseline_performance,
                            evaluate_baseline_survival_performance,
                            get_device_memory_info, get_optimal_device)

        # --------- Sanity checks on args ---------
        # 1. survival variables consistency
        if (args.surv_event_var is None) != (args.surv_time_var is None):
            parser.error(
                "Both --surv_event_var and --surv_time_var must be provided together or left as None."
            )

        # 2. required variables for model classes
        if args.model_class not in ("supervised_vae", "CrossModalPred"):
            if not any([args.target_variables, args.surv_event_var]):
                parser.error(
                    "When selecting a model other than 'supervised_vae' or "
                    "'CrossModalPred', you must provide at least one of "
                    "--target_variables, or survival variables (--surv_event_var and "
                    "--surv_time_var)"
                )

        # 3. Check for compatibility of fusion_type with CrossModalPred
        if args.fusion_type == "early":
            if args.model_class == "CrossModalPred":
                parser.error(
                    "The 'CrossModalPred' model cannot be used with early fusion "
                    "type. Use --fusion_type intermediate instead."
                )

        # 4. Handle device selection with MPS support
        # Support legacy --use_gpu flag for backward compatibility
        if args.use_gpu:
            warnings.warn(
                "--use_gpu is deprecated. Use --device instead.",
                DeprecationWarning,
            )
            # If --device is not explicitly set (still at default auto), let auto-detection handle it
            if args.device != "auto":
                # If both --use_gpu and explicit --device are provided, respect
                # --device but warn
                device_preference = args.device
                print(
                    f"[WARN] Both --use_gpu and --device {args.device} specified. "
                    f"Using --device {args.device}."
                )
            else:
                # Let auto-detection find the best GPU device (CUDA or MPS)
                device_preference = "auto"
        else:
            device_preference = args.device

        # Get optimal device using new device detection
        device_str, device_type = get_optimal_device(device_preference)

        # Print device information
        print(f"[INFO] Using device: {device_str}")
        if device_str != "cpu":
            memory_info = get_device_memory_info(device_str)
            print(f"[INFO] Device name: {memory_info['device_name']}")
            if device_str == "cuda":
                print(f"[INFO] Available CUDA devices: {memory_info['device_count']}")

        # gnn
        if args.model_class == "GNN":
            if not args.gnn_conv_type:
                warnings.warn(
                    "\n\n!!! When running GNN, set --gnn_conv_type (GC/GCN/SAGE). "
                    "Falling back to GC !!!\n"
                )
                time.sleep(3)
                gnn_conv_type = "GC"
            else:
                gnn_conv_type = args.gnn_conv_type
        else:
            gnn_conv_type = None

        # CrossModalPred IO layers
        input_layers = args.input_layers
        output_layers = args.output_layers
        datatypes = args.data_types.strip().split(",")
        if args.model_class == "CrossModalPred":
            if args.input_layers:
                input_layers = input_layers.strip().split(",")
                if not all(layer in datatypes for layer in input_layers):
                    raise ValueError(
                        f"Input layers {input_layers} are not a valid subset of the "
                        f"data types: ({datatypes})."
                    )
            if args.output_layers:
                output_layers = output_layers.strip().split(",")
                if not all(layer in datatypes for layer in output_layers):
                    raise ValueError(
                        f"Output layers {output_layers} are not a valid subset of the "
                        f"data types: ({datatypes})."
                    )

        # paths
        if not os.path.exists(args.data_path):
            raise FileNotFoundError(
                f"Input --data_path doesn't exist at: {args.data_path}"
            )
        if not os.path.exists(args.outdir):
            raise FileNotFoundError(f"Path to --outdir doesn't exist at: {args.outdir}")

        available_models = {
            "DirectPred": (DirectPred, "DirectPred"),
            "supervised_vae": (supervised_vae, "supervised_vae"),
            "MultiTripletNetwork": (
                MultiTripletNetwork,
                "MultiTripletNetwork",
            ),
            "CrossModalPred": (CrossModalPred, "CrossModalPred"),
            "GNN": (GNN, "GNN"),
            "RandomForest": ("RandomForest", None),
            "XGBoost": ("XGBoost", None),
            "SVM": ("SVM", None),
            "RandomSurvivalForest": ("RandomSurvivalForest", None),
        }

        model_info = available_models.get(args.model_class)
        if model_info is None:
            raise ValueError(f"Unsupported model class {args.model_class}")
        model_class, config_name = model_info

        # Set concatenate to True to use early fusion, otherwise intermediate
        concatenate = args.fusion_type == "early" and args.model_class != "GNN"

        # covariates
        if args.covariates:
            if args.model_class == "GNN":  # Covariates not yet supported for GNNs
                warnings.warn(
                    "\n\n!!! Covariates are currently not supported for GNN models, "
                    "they will be ignored. !!!\n"
                )
                time.sleep(3)
                covariates = None
            else:
                covariates = args.covariates.strip().split(",")
        else:
            covariates = None

        # Autodetect HDF5 inputs: if any modality is supplied as
        # .h5 instead of .csv (in either the train/ or test/
        # split), use the HDF5-backed loader. clin.csv is still
        # required as CSV by the stock DataImporter.
        h5_present = any(
            glob.glob(os.path.join(args.data_path, split, f"{dt}.h5"))
            for split in ("train", "test")
            for dt in datatypes
        )
        if h5_present:
            from .h5_dataloader import H5DataImporter as _DataImporter
            print("[INFO] HDF5 modality files detected "
                  "-- using H5DataImporter.")
        else:
            _DataImporter = DataImporter

        data_importer = _DataImporter(
            path=args.data_path,
            data_types=datatypes,
            covariates=covariates,
            concatenate=concatenate,
            log_transform=args.log_transform == "True",
            variance_threshold=args.variance_threshold / 100,
            correlation_threshold=args.correlation_threshold,
            restrict_to_features=args.restrict_to_features,
            min_features=args.features_min,
            top_percentile=args.features_top_percentile,
            processed_dir="_".join(["processed", args.prefix]),
            downsample=args.subsample,
        )

        # import data
        tracemalloc.start()
        train_dataset, test_dataset = data_importer.import_data()

        # classical ML baselines
        if args.model_class == "XGBoost":
            try:
                from xgboost import XGBClassifier  # noqa: F401
            except Exception:
                raise ImportError(
                    "XGBoost is not available. On macOS, install the OpenMP runtime: "
                    "brew install libomp"
                )
        if args.model_class in ["RandomForest", "SVM", "XGBoost"]:
            if args.target_variables:
                var = args.target_variables.strip().split(",")[0]
                print(f"Training {args.model_class} on variable: {var}")
                metrics, predictions = evaluate_baseline_performance(
                    train_dataset,
                    test_dataset,
                    variable_name=var,
                    methods=[args.model_class],
                    n_folds=5,
                    n_jobs=args.threads,
                )
                metrics.to_csv(
                    os.path.join(args.outdir, ".".join([args.prefix, "stats.csv"])),
                    header=True,
                    index=False,
                )
                predictions.to_csv(
                    os.path.join(
                        args.outdir,
                        ".".join([args.prefix, "predicted_labels.csv"]),
                    ),
                    header=True,
                    index=False,
                )
                print(f"{args.model_class} evaluation complete. Results saved.")
                sys.exit(0)
            else:
                raise ValueError(
                    "At least one target variable is required to run "
                    "RandomForest/SVM/XGBoost models. Set --target_variables"
                )

        if args.model_class == "RandomSurvivalForest":
            if args.surv_event_var and args.surv_time_var:
                print(
                    f"Training {args.model_class} on survival variables: "
                    f"{args.surv_event_var} and {args.surv_time_var}"
                )
                metrics, predictions = evaluate_baseline_survival_performance(
                    train_dataset,
                    test_dataset,
                    args.surv_time_var,
                    args.surv_event_var,
                    n_folds=5,
                    n_jobs=int(args.threads),
                )
                metrics.to_csv(
                    os.path.join(args.outdir, ".".join([args.prefix, "stats.csv"])),
                    header=True,
                    index=False,
                )
                predictions.to_csv(
                    os.path.join(
                        args.outdir,
                        ".".join([args.prefix, "predicted_labels.csv"]),
                    ),
                    header=True,
                    index=False,
                )
                print(f"{args.model_class} evaluation complete. Results saved.")
                sys.exit(0)
            else:
                raise ValueError(
                    "Missing survival variables. Set --surv_event_var --surv_time_var"
                )
    # GNN overlay (training mode only - inference mode already handled this)
    if args.model_class == "GNN" and train_dataset is not None:
        # Check if user provided a custom graph
        if args.user_graph is not None:
            print(f"[INFO] Using user-provided network from: {args.user_graph}")
            from flexynesis.data import read_user_graph

            graph_df = read_user_graph(args.user_graph)
            print(f"[INFO] Loaded {len(graph_df)} interactions from user graph")
        else:
            # Fallback to STRING DB (default behavior)
            print(
                "[INFO] No user graph provided. Using STRING DB network (default)"
            )
            obj = STRING(
                os.path.join(args.data_path, "_".join(["processed", args.prefix])),
                args.string_organism,
                args.string_node_name,
            )
            graph_df = obj.graph_df

        # Use data_types order from args for consistent modality ordering
        modality_order = args.data_types.split(",")
        # Overlay the graph onto datasets
        train_dataset = MultiOmicDatasetNW(
            train_dataset, graph_df, modality_order=modality_order
        )
        train_dataset.print_stats()
        test_dataset = MultiOmicDatasetNW(
            test_dataset, graph_df, modality_order=modality_order
        )

    # Training only happens when train_dataset exists (not in inference mode)
    if train_dataset is not None:
        # feature logs
        feature_logs = data_importer.feature_logs
        for key in feature_logs.keys():
            feature_logs[key].to_csv(
                os.path.join(
                    args.outdir,
                    ".".join([args.prefix, "feature_logs", key, "csv"]),
                ),
                header=True,
                index=False,
            )

        # tuner
        tuner = HyperparameterTuning(
            dataset=train_dataset,
            model_class=model_class,
            target_variables=(
                args.target_variables.strip().split(",")
                if args.target_variables is not None
                else []
            ),
            batch_variables=None,
            surv_event_var=args.surv_event_var,
            surv_time_var=args.surv_time_var,
            config_name=config_name,
            config_path=args.config_path,
            n_iter=int(args.hpo_iter),
            use_loss_weighting=args.use_loss_weighting == "True",
            val_size=args.val_size,
            use_cv=args.use_cv,
            early_stop_patience=int(args.early_stop_patience),
            device_type=device_type,
            gnn_conv_type=gnn_conv_type,
            use_edge_weights=not args.disable_edge_weighting,
            gnn_readout=args.gnn_readout,
            input_layers=input_layers,
            output_layers=output_layers,
            num_workers=args.num_workers,
        )

        # do a hyperparameter search training multiple models and get the best configuration
        model, best_params = tuner.perform_tuning(hpo_patience=args.hpo_patience)

    # if fine-tuning is enabled; fine tune the model on a portion of test samples
    finetune_dataset = None  # captures the Finetunesamples for predicted_label
    if args.finetuning_samples != 0:
        from .main import FineTuner

        finetune_indices = None
        all_indices = range(len(test_dataset))

        if isinstance(args.finetuning_samples, int):  # usual path when an int is given
            finetuneSampleN = args.finetuning_samples
            print(
                "[INFO] Finetuning the model on ",
                finetuneSampleN,
                "test samples",
            )
            # split test dataset into finetuning and holdout datasets
            import random as _random
            finetune_indices = _random.sample(list(all_indices), finetuneSampleN)
        else:
            provided_samples = None
            with open(args.finetuning_samples, "r") as f:
                # ATENTION this functionality expects the IDS to be Atomic and
                # seperate in each line; extend for a single line seperated by
                # " " or ","
                lines = [line.strip() for line in f.readlines()]
                provided_samples = lines

            if len(provided_samples) == 0:
                raise ValueError(f"Finetunsample file is empty: {args.finetuning_samples}")

            # Check if All Given IDS are in Dataset. Happens if given featurres do not contain ID
            if not set(provided_samples).issubset(set(test_dataset.samples)):
                missing = set(provided_samples) - set(test_dataset.samples)
                if len(missing) < 15:
                    raise ValueError(
                        f"{len(missing)} sample(s) not found in reference file: {sorted(missing)}"
                    )
                else:
                    raise ValueError(
                        f"{len(missing)} sample(s) not found in reference file: "
                        f"{sorted(missing)[:15]} and more"
                    )
            if isinstance(test_dataset.samples, list):
                finetune_indices = [test_dataset.samples.index(sampleid) for sampleid in provided_samples]
            else:
                # Might be superfluis but idk if samples could be passed as
                # something else
                raise TypeError(
                    "train_dataset samples stored not as List but as "
                    f"{type(test_dataset.samples)}"
                )

        holdout_indices = list(set(all_indices) - set(finetune_indices))
        finetune_dataset = test_dataset.subset(finetune_indices)
        holdout_dataset = test_dataset.subset(holdout_indices)

        # Move model to best available device for finetuning
        _ft_original_device = next(model.parameters()).device
        if torch.cuda.is_available():
            _ft_device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            _ft_device = torch.device("mps")
        else:
            _ft_device = _ft_original_device
        if _ft_device != _ft_original_device:
            print(f"[INFO] Moving model to {_ft_device} for finetuning")
            model.to(_ft_device)

        # fine tune on the finetuning dataset; freeze the encoders
        finetuner = FineTuner(model, finetune_dataset)
        finetuner.run_experiments()

        # update the model to finetuned model; restore original device for inference
        model = finetuner.model
        model.to(_ft_original_device).eval()
        # update the test dataset to exclude finetuning samples
        test_dataset = holdout_dataset

    # get sample embeddings and save
    print("[INFO] Extracting sample embeddings")
    if train_dataset is not None:
        embeddings_train = model.transform(train_dataset)
        embeddings_train.to_csv(
            os.path.join(args.outdir, ".".join([args.prefix, "embeddings_train.csv"])),
            header=True,
        )
    embeddings_test = model.transform(test_dataset)
    embeddings_test.to_csv(
        os.path.join(args.outdir, ".".join([args.prefix, "embeddings_test.csv"])),
        header=True,
    )

    metrics_df = None

    # evaluate predictions;  (if any supervised learning happened)
    if any([args.target_variables, args.surv_event_var]):
        if (
            not args.disable_marker_finding and train_dataset is not None
        ):  # unless marker discovery is disabled
            # compute feature importance values
            if args.feature_importance_method == "Both":
                explainers = ["IntegratedGradients", "GradientShap"]
            else:
                explainers = [args.feature_importance_method]

            captum_sample_cap = 10000
            if len(train_dataset) > captum_sample_cap:
                print(
                    f"[INFO] Subsampling {captum_sample_cap} of {len(train_dataset)} "
                    "training samples for Captum feature importance"
                )
                import random
                random.seed(42)
                captum_indices = random.sample(range(len(train_dataset)), captum_sample_cap)
                captum_dataset = train_dataset.subset(captum_indices)
            else:
                captum_dataset = train_dataset

            for explainer in explainers:
                print(
                    "[INFO] Computing variable importance scores using explainer: ",
                    explainer,
                )
                for var in model.target_variables:
                    model.compute_feature_importance(
                        captum_dataset,
                        var,
                        steps_or_samples=25,
                        method=explainer,
                    )
                df_imp = pd.concat(
                    [
                        model.feature_importances[x]
                        for x in model.target_variables
                    ],
                    ignore_index=True,
                )
                df_imp["explainer"] = explainer
                df_imp.to_csv(
                    os.path.join(
                        args.outdir,
                        ".".join(
                            [
                                args.prefix,
                                "feature_importance",
                                explainer,
                                "csv",
                            ]
                        ),
                    ),
                    header=True,
                    index=False,
                )

        # print known/predicted labels
        if train_dataset is not None:
            predicted_labels = pd.concat(
                [
                    get_predicted_labels(
                        model.predict(train_dataset),
                        train_dataset,
                        "train",
                        args.model_class,
                    ),
                    get_predicted_labels(
                        model.predict(test_dataset),
                        test_dataset,
                        "test",
                        args.model_class,
                    ),
                ],
                ignore_index=True,
            )
        elif finetune_dataset is not None:
            predicted_labels = pd.concat(
                [
                    get_predicted_labels(
                        model.predict(finetune_dataset),
                        finetune_dataset,
                        "finetune",
                        args.model_class,
                    ),
                    get_predicted_labels(
                        model.predict(test_dataset),
                        test_dataset,
                        "test",
                        args.model_class,
                    ),
                ],
                ignore_index=True,
            )
        else:
            predicted_labels = get_predicted_labels(
                model.predict(test_dataset),
                test_dataset,
                "test",
                args.model_class,
            )
        predicted_labels.to_csv(
            os.path.join(args.outdir, ".".join([args.prefix, "predicted_labels.csv"])),
            header=True,
            index=False,
        )

        print("[INFO] Computing model evaluation metrics")
        metrics_df = evaluate_wrapper(
            args.model_class,
            model.predict(test_dataset),
            test_dataset,
            surv_event_var=model.surv_event_var,
            surv_time_var=model.surv_time_var,
        )

    # for architectures with decoders; evaluate reconstruction performance
    if args.model_class in ("supervised_vae", "CrossModalPred"):
        from .utils import evaluate_reconstruction

        print("[INFO] Computing reconstruction metrics")
        recon_df = evaluate_reconstruction(model, test_dataset, args.model_class)
        metrics_df = (
            recon_df
            if metrics_df is None
            else pd.concat([metrics_df, recon_df], ignore_index=True)
        )

    if metrics_df is not None:
        metrics_df.to_csv(
            os.path.join(args.outdir, ".".join([args.prefix, "stats.csv"])),
            header=True,
            index=False,
        )

    # for architectures with decoders; optionally print decoded output layers
    if args.print_decoded and args.model_class in ("supervised_vae", "CrossModalPred"):
        print("[INFO] Printing decoded output layers")
        # In inference mode, only decode test dataset
        if train_dataset is not None:
            output_layers_train = model.decode(train_dataset)
            for layer in output_layers_train.keys():
                output_layers_train[layer].to_csv(
                    os.path.join(
                        args.outdir,
                        ".".join([args.prefix, "train_decoded", layer, "csv"]),
                    ),
                    header=True,
                )
        output_layers_test = model.decode(test_dataset)
        for layer in output_layers_test.keys():
            output_layers_test[layer].to_csv(
                os.path.join(
                    args.outdir,
                    ".".join([args.prefix, "test_decoded", layer, "csv"]),
                ),
                header=True,
            )

    # evaluate off-the-shelf methods on the main target variable
    if args.evaluate_baseline_performance:
        print(
            "[INFO] Computing off-the-shelf method performance on first target variable:",
            model.target_variables[0],
        )
        var = model.target_variables[0]
        metrics = pd.DataFrame()

        # in the case when GNNEarly was used, the we use the initial multiomicdataset for train/test
        # because GNNEarly requires a modified dataset structure to fit the networks (temporary solution)
        if args.model_class == "GNN":
            train = getattr(train_dataset, "multiomic_dataset", train_dataset)
            test = getattr(test_dataset, "multiomic_dataset", test_dataset)
        else:
            train = train_dataset
            test = test_dataset

        if var != model.surv_event_var:
            metrics, predictions = evaluate_baseline_performance(
                train,
                test,
                variable_name=var,
                methods=["RandomForest", "SVM", "XGBoost"],
                n_folds=5,
                n_jobs=int(args.threads),
            )
            predictions.to_csv(
                os.path.join(
                    args.outdir,
                    ".".join([args.prefix, "baseline.predicted_labels.csv"]),
                ),
                header=True,
                index=False,
            )

        if model.surv_event_var and model.surv_time_var:
            print(
                "[INFO] Computing off-the-shelf method performance on survival "
                "variable:",
                model.surv_time_var,
            )
            metrics_baseline_survival, _ = evaluate_baseline_survival_performance(
                train,
                test,
                model.surv_time_var,
                model.surv_event_var,
                n_folds=5,
                n_jobs=int(args.threads),
            )
            metrics = pd.concat(
                [metrics, metrics_baseline_survival], axis=0, ignore_index=True
            )

        if not metrics.empty:
            metrics.to_csv(
                os.path.join(
                    args.outdir, ".".join([args.prefix, "baseline.stats.csv"])
                ),
                header=True,
                index=False,
            )

    # save the trained model in file; also save finetuned model when in inference mode
    if not in_infer or args.finetuning_samples != 0:
        if not args.safetensors:
            model_path = os.path.join(args.outdir, ".".join([args.prefix, "final_model.pth"]))
            torch.save(model, model_path)
        else:
            from safetensors.torch import save_file as _save_file
            model_path = os.path.join(
                args.outdir,
                ".".join([args.prefix, "final_model.safetensors"]),
            )
            _save_file(model.state_dict(), model_path)
        if in_infer and args.finetuning_samples != 0:
            print(f"[INFO] Finetuned model saved to {model_path}")
        # save model config as JSON
        import json as _json
        config = {
            "model_class": model.__class__.__name__,
            "model_module": model.__class__.__module__,
        }
        # Common attributes to save
        common_attrs = [
            "input_dims",
            "layers",
            "input_layers",
            "output_layers",
            "device_type",
            "target_variables",
            "surv_event_var",
            "surv_time_var",
            "config",
            "current_epoch",
            "num_layers",
        ]
        for attr in common_attrs:
            if hasattr(model, attr):
                config[attr] = getattr(model, attr)
        if hasattr(model, "layers"):
            config["num_layers"] = len(model.layers)

        if hasattr(model, "config"):
            model_specific_config = model.config
            config.update(model_specific_config)

        config_path = os.path.join(
            args.outdir, ".".join([args.prefix, "final_model_config.json"])
        )
        with open(config_path, "w") as f:
            _json.dump(config, f, indent=2, default=str)

    # --- write inference artifacts joblib (auto-generated after training) ---
    if train_dataset is not None:  # Only save artifacts in training mode
        try:
            import joblib

            artifacts = {
                "schema_version": 1,
                "data_types": (
                    list(data_importer.train_features.keys())
                    if hasattr(data_importer, "train_features")
                    else args.data_types.split(",")
                ),  # Use actual data structure keys (e.g. ['all'] for early
                # fusion
                "original_modalities": args.data_types.split(
                    ","
                ),  # Original modalities from CLI before concatenation
                "target_variables": (
                    args.target_variables.split(",") if args.target_variables else []
                ),
                "feature_lists": (
                    data_importer.train_features
                    if hasattr(data_importer, "train_features")
                    else {}
                ),
                "transforms": (
                    data_importer.scalers if hasattr(data_importer, "scalers") else {}
                ),
                "label_encoders": (
                    data_importer.label_encoders
                    if hasattr(data_importer, "label_encoders")
                    else {}
                ),
                "covariate_vars": (
                    covariates if covariates is not None else []
                ),  # Store covariate variable names
                "join_key": args.join_key,
                "string_organism": args.string_organism,
                "string_node_name": args.string_node_name,
            }

            if not args.safetensors:
                joblib_path = os.path.join(
                    args.outdir, ".".join([args.prefix, "artifacts.joblib"])
                )
                joblib.dump(artifacts, joblib_path)
                print(f"[INFO] Wrote inference artifacts to {joblib_path}")

            elif args.safetensors:
                import numpy as np
                from sklearn.preprocessing import (LabelEncoder,
                                                   OrdinalEncoder,
                                                   StandardScaler)

                json_ready = {
                    "schema_version": artifacts["schema_version"],
                    "data_types": artifacts["data_types"],
                    "original_modalities": artifacts["original_modalities"],
                    "target_variables": artifacts["target_variables"],
                    "covariate_vars": artifacts["covariate_vars"],
                    "join_key": artifacts["join_key"],
                    "string_organism": artifacts["string_organism"],
                    "string_node_name": artifacts["string_node_name"],
                    "feature_lists": {
                        modality: list(features)
                        for modality, features in artifacts["feature_lists"].items()
                    },
                    "transforms": {},
                    "label_encoders": {},
                }

                # Convert StandardScaler objects
                for modality, scaler in artifacts["transforms"].items():
                    if scaler is None:
                        json_ready["transforms"][modality] = None
                        continue
                    if not isinstance(scaler, StandardScaler):
                        raise ValueError(
                            f"Unsupported scaler type for modality '{modality}': "
                            f"{type(scaler).__name__}."
                        )
                    scaler_dict = {
                        "type": "StandardScaler",
                        "with_mean": scaler.with_mean,
                        "with_std": scaler.with_std,
                    }
                    if hasattr(scaler, "mean_"):
                        scaler_dict["mean"] = scaler.mean_.tolist()
                    if hasattr(scaler, "scale_"):
                        scaler_dict["scale"] = scaler.scale_.tolist()
                    if hasattr(scaler, "var_"):
                        scaler_dict["var"] = scaler.var_.tolist()
                    if hasattr(scaler, "n_features_in_"):
                        scaler_dict["n_features_in"] = int(scaler.n_features_in_)
                    if hasattr(scaler, "feature_names_in_"):
                        scaler_dict["feature_names_in"] = (
                            scaler.feature_names_in_.tolist()
                        )
                    if hasattr(scaler, "n_samples_seen_"):
                        n_samples = scaler.n_samples_seen_
                        scaler_dict["n_samples_seen"] = (
                            n_samples.tolist()
                            if isinstance(n_samples, np.ndarray)
                            else int(n_samples)
                        )
                    json_ready["transforms"][modality] = scaler_dict

                # Convert LabelEncoder/OrdinalEncoder objects
                for variable, encoder in artifacts["label_encoders"].items():
                    if encoder is None:
                        json_ready["label_encoders"][variable] = None
                        continue
                    if isinstance(encoder, LabelEncoder):
                        encoder_dict = {
                            "type": "LabelEncoder",
                            "classes": encoder.classes_.tolist(),
                        }
                    elif isinstance(encoder, OrdinalEncoder):
                        encoder_dict = {
                            "type": "OrdinalEncoder",
                            "categories": [
                                cat.tolist() for cat in encoder.categories_
                            ],
                            "handle_unknown": encoder.handle_unknown,
                            "unknown_value": encoder.unknown_value,
                        }
                        if hasattr(encoder, "encoded_missing_value"):
                            val = encoder.encoded_missing_value
                            encoder_dict["encoded_missing_value"] = (
                                "__NaN__"
                                if isinstance(val, float) and np.isnan(val)
                                else val
                            )
                        if hasattr(encoder, "n_features_in_"):
                            encoder_dict["n_features_in"] = int(encoder.n_features_in_)
                        if hasattr(encoder, "feature_names_in_"):
                            encoder_dict["feature_names_in"] = (
                                encoder.feature_names_in_.tolist()
                            )
                        if hasattr(encoder, "_missing_indices"):
                            missing_indices = encoder._missing_indices
                            encoder_dict["_missing_indices"] = (
                                {str(k): v for k, v in missing_indices.items()}
                                if isinstance(missing_indices, dict)
                                else missing_indices
                            )
                        if hasattr(encoder, "_infrequent_enabled"):
                            encoder_dict["_infrequent_enabled"] = (
                                encoder._infrequent_enabled
                            )
                    else:
                        raise ValueError(
                            f"Unknown encoder type: {type(encoder).__name__}"
                        )
                    json_ready["label_encoders"][variable] = encoder_dict

                json_path = os.path.join(
                    args.outdir, ".".join([args.prefix, "artifacts.json"])
                )
                with open(json_path, "w") as f:
                    json.dump(json_ready, f, indent=2)
                print(f"[INFO] Wrote inference artifacts to {json_path}")

        except Exception as e:
            print(f"[WARN] Could not write inference artifacts: {e}")
