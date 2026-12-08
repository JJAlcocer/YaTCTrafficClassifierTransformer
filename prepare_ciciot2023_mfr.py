import argparse
import binascii
import os
import random
from pathlib import Path
import numpy as np
from PIL import Image
import scapy.all as scapy


def packet_pair_to_hex(pkt_header, pkt_payload):
    header_hex = binascii.hexlify(pkt_header).decode()
    payload_hex = binascii.hexlify(pkt_payload).decode()
    header_hex = header_hex.replace(payload_hex, "") if payload_hex else header_hex

    if len(header_hex) > 160:
        header_hex = header_hex[:160]
    elif len(header_hex) < 160:
        header_hex += "0" * (160 - len(header_hex))

    if len(payload_hex) > 480:
        payload_hex = payload_hex[:480]
    elif len(payload_hex) < 480:
        payload_hex += "0" * (480 - len(payload_hex))

    return header_hex + payload_hex


def build_mfr_image(packet_chunks):
    # Each packet chunk contributes 160 hex chars (80 bytes) + 480 hex chars (240 bytes) = 320 bytes.
    # 5 packets * 320 bytes = 1600 bytes = 40x40 grayscale matrix.
    chunks = list(packet_chunks[:5])
    while len(chunks) < 5:
        chunks.append((b"", b""))

    hex_str = "".join(packet_pair_to_hex(h, p) for h, p in chunks)
    arr = np.array([int(hex_str[i : i + 2], 16) for i in range(0, len(hex_str), 2)], dtype=np.uint8)
    return Image.fromarray(arr.reshape(40, 40))


def extract_flows_from_pcap(pcap_path, max_flows=300, pkts_per_flow=5):
    flows = []
    current_flow = []

    with scapy.PcapReader(str(pcap_path)) as reader:
        for pkt in reader:
            if "IP" not in pkt:
                continue
            ip_bytes = bytes(pkt["IP"])
            raw_bytes = bytes(pkt["Raw"]) if "Raw" in pkt else b""
            current_flow.append((ip_bytes, raw_bytes))

            if len(current_flow) == pkts_per_flow:
                flows.append(build_mfr_image(current_flow))
                current_flow = []
                if len(flows) >= max_flows:
                    break

    if current_flow and len(flows) < max_flows:
        flows.append(build_mfr_image(current_flow))

    return flows


def main():
    parser = argparse.ArgumentParser(description="Convert downloaded CICIoT2023 PCAPs into YaTC MFR train/test PNGs")
    parser.add_argument("--pcap_dir", type=str, default="./data", help="Folder containing *.pcap files")
    parser.add_argument("--out_dir", type=str, default="./data/CICIoT2023_MFR", help="Output MFR dataset folder")
    parser.add_argument("--max_flows_per_class", type=int, default=300, help="Max 5-packet MFR samples per PCAP class")
    parser.add_argument("--train_ratio", type=float, default=0.8, help="Fraction of samples placed in train/")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    pcap_files = sorted(Path(args.pcap_dir).glob("*.pcap"))
    if not pcap_files:
        raise FileNotFoundError(f"No .pcap files found in {args.pcap_dir}")

    for pcap_file in pcap_files:
        class_name = pcap_file.stem
        print(f"Processing {pcap_file.name} -> class '{class_name}'...")
        images = extract_flows_from_pcap(pcap_file, max_flows=args.max_flows_per_class)
        rng.shuffle(images)

        split_idx = int(len(images) * args.train_ratio)
        train_imgs = images[:split_idx]
        test_imgs = images[split_idx:]

        train_cls_dir = Path(args.out_dir) / "train" / class_name
        test_cls_dir = Path(args.out_dir) / "test" / class_name
        train_cls_dir.mkdir(parents=True, exist_ok=True)
        test_cls_dir.mkdir(parents=True, exist_ok=True)

        for idx, img in enumerate(train_imgs):
            img.save(train_cls_dir / f"{class_name}_train_{idx:04d}.png")
        for idx, img in enumerate(test_imgs):
            img.save(test_cls_dir / f"{class_name}_test_{idx:04d}.png")

        print(f"  Saved {len(train_imgs)} train and {len(test_imgs)} test PNGs")


if __name__ == "__main__":
    main()
