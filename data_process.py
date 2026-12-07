import argparse
import binascii
import glob
import os
import numpy as np
from PIL import Image
import scapy.all as scapy
from tqdm import tqdm


def makedir(path):
    os.makedirs(path, exist_ok=True)


def read_MFR_bytes(pcap_dir):
    packets = scapy.rdpcap(pcap_dir)
    data = []
    for packet in packets:
        if 'IP' not in packet:
            continue
        header = (binascii.hexlify(bytes(packet['IP']))).decode()
        try:
            payload = (binascii.hexlify(bytes(packet['Raw']))).decode()
            header = header.replace(payload, '')
        except Exception:
            payload = ''
        if len(header) > 160:
            header = header[:160]
        elif len(header) < 160:
            header += '0' * (160 - len(header))
        if len(payload) > 480:
            payload = payload[:480]
        elif len(payload) < 480:
            payload += '0' * (480 - len(payload))
        data.append((header, payload))
        if len(data) >= 5:
            break
    if len(data) < 5:
        for _ in range(5 - len(data)):
            data.append(('0' * 160, '0' * 480))
    final_data = ''
    for h, p in data:
        final_data += h
        final_data += p
    return final_data


def MFR_generator(flows_pcap_path, output_path):
    flows = glob.glob(os.path.join(flows_pcap_path, "*", "*", "*.pcap"))
    makedir(output_path)
    makedir(os.path.join(output_path, "train"))
    makedir(os.path.join(output_path, "test"))
    classes = glob.glob(os.path.join(flows_pcap_path, "*", "*"))
    for cla in tqdm(classes):
        makedir(cla.replace(flows_pcap_path, output_path, 1))
    for flow in tqdm(flows):
        content = read_MFR_bytes(flow)
        content = np.array([int(content[i:i + 2], 16) for i in range(0, len(content), 2)])
        fh = np.reshape(content, (40, 40))
        fh = np.uint8(fh)
        im = Image.fromarray(fh)
        out_file = flow.replace('.pcap', '.png').replace(flows_pcap_path, output_path, 1)
        im.save(out_file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate 40x40 MFR PNG images from flow PCAP files')
    parser.add_argument('--input_dir', required=True, type=str, help='Path to flow PCAP root folder')
    parser.add_argument('--output_dir', required=True, type=str, help='Path to output MFR PNG folder')
    args = parser.parse_args()
    MFR_generator(args.input_dir, args.output_dir)
