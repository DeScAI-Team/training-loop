import os
import torch
import deepspeed
from torch.utils.data import DataLoader, DistributedSampler
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    set_seed,
)
from datasets import load_from_disk, concatenate_datasets
import yaml
from datetime import datetime
import logging
from tqdm import tqdm


class MixtralTrainer:
    def __init__(self, config_path):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.setup_logging()
        self.setup_distributed()

    def setup_distributed(self):
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        deepspeed.init_distributed(dist_backend="nccl")
        self.world_size = int(os.environ["WORLD_SIZE"])
        self.rank = int(os.environ["RANK"])

    def setup_logging(self):
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
        )
        self.logger = logging.getLogger(__name__)

    def load_model_and_tokenizer(self):
        self.logger.info("Loading Mixtral 8x22B model...")

        # 4-bit quantization
        model = AutoModelForCausalLM.from_pretrained(
            self.config["model_name"],
            torch_dtype=torch.bfloat16,
            device_map="auto",
            load_in_4bit=True,
            use_cache=False,
            trust_remote_code=True,
        )

        # Enable gradient checkpointing
        model.gradient_checkpointing_enable()

        tokenizer = AutoTokenizer.from_pretrained(
            self.config["model_name"], padding_side="right", use_fast=True
        )

        # Set pad token if not present
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        return model, tokenizer

    def load_datasets(self):
        """Load and prepare tokenized datasets"""
        self.logger.info("Loading tokenized datasets...")

        # Load all shards
        datasets = []
        for shard_dir in self.config["data_dirs"]:
            if os.path.exists(shard_dir):
                ds = load_from_disk(shard_dir)
                datasets.append(ds)
                self.logger.info(f"Loaded shard {shard_dir}: {len(ds)} samples")

        # Concatenate all shards
        full_dataset = concatenate_datasets(datasets)

        # Split train/validation
        split_dataset = full_dataset.train_test_split(
            test_size=self.config["val_split"], seed=self.config["seed"]
        )

        return split_dataset["train"], split_dataset["test"]

    def create_data_loaders(self, train_dataset, val_dataset):
        """Create distributed data loaders"""

        train_sampler = DistributedSampler(
            train_dataset, num_replicas=self.world_size, rank=self.rank, shuffle=True
        )

        val_sampler = DistributedSampler(
            val_dataset, num_replicas=self.world_size, rank=self.rank, shuffle=False
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config["per_device_batch_size"],
            sampler=train_sampler,
            num_workers=self.config["num_workers"],
            pin_memory=True,
            drop_last=True,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config["per_device_batch_size"],
            sampler=val_sampler,
            num_workers=self.config["num_workers"],
            pin_memory=True,
            drop_last=False,
        )

        return train_loader, val_loader

    def train(self):
        """Main training loop"""
        set_seed(self.config["seed"])

        model, tokenizer = self.load_model_and_tokenizer()

        train_dataset, val_dataset = self.load_datasets()

        train_loader, val_loader = self.create_data_loaders(train_dataset, val_dataset)

        # Initialize DeepSpeed
        model_engine, optimizer, _, _ = deepspeed.initialize(
            model=model,
            model_parameters=model.parameters(),
            config=self.config["deepspeed_config"],
        )

        # Training loop
        global_step = 0
        for epoch in range(self.config["num_epochs"]):
            model_engine.train()
            train_loader.sampler.set_epoch(epoch)

            progress_bar = tqdm(
                train_loader,
                desc=f"Epoch {epoch + 1}/{self.config['num_epochs']}",
                disable=(self.rank != 0),
            )

            for batch in progress_bar:
                # Move batch to GPU
                input_ids = batch["input_ids"].cuda()
                attention_mask = batch["attention_mask"].cuda()
                labels = input_ids.clone()

                # Forward pass
                outputs = model_engine(
                    input_ids=input_ids, attention_mask=attention_mask, labels=labels
                )

                loss = outputs.loss

                # Backward pass
                model_engine.backward(loss)
                model_engine.step()

                # Logging
                if self.rank == 0 and global_step % self.config["log_steps"] == 0:
                    self.logger.info(
                        f"Step {global_step}, Loss: {loss.item():.4f}, "
                        f"LR: {optimizer.param_groups[0]['lr']:.2e}"
                    )

                global_step += 1

                # Save checkpoint
                if global_step % self.config["save_steps"] == 0:
                    self.save_checkpoint(model_engine, global_step)

            # Validation
            if epoch % self.config["eval_epochs"] == 0:
                self.evaluate(model_engine, val_loader, epoch)

        # Final save
        self.save_checkpoint(model_engine, "final")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--deepspeed", type=str, required=True)
    args = parser.parse_args()

    trainer = MixtralTrainer(args.config)
    trainer.train()
