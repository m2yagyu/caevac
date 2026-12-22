from .cli import main

# 並列計算（spawn 方式）で子プロセスがこのファイルを読み込んでも main() を再実行しないための判定
if __name__ == "__main__":
    main()
