import subprocess
import sys

commands = [
    [sys.executable, 'src/cv_dogs.py', '--data_dir', 'data/dogs'],
    [sys.executable, 'src/nlp_fake_news.py', '--data_dir', 'data/fake_news'],
]

for cmd in commands:
    print('\nЗапускаю:', ' '.join(cmd))
    subprocess.run(cmd, check=True)
