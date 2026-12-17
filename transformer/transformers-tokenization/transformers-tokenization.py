class SimpleTokenizer:
    def __init__(self):
        self.word_to_id = {}
        self.id_to_word = {}
        self.vocab_size = 0
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"

    def build_vocab(self, texts: list[str]) -> None:
        """
        Builds the vocabulary in place.
        """
        self.words = { word.lower() for words in texts for word in words.split()}
        self.word_to_id[self.pad_token] = 0
        self.word_to_id[self.unk_token] = 1
        self.word_to_id[self.bos_token] = 2
        self.word_to_id[self.eos_token] = 3
        self.id_to_word[self.pad_token] = 0
        self.id_to_word[self.unk_token] = 1
        self.id_to_word[self.bos_token] = 2
        self.id_to_word[self.eos_token] = 3

        for i,word in enumerate(sorted(self.words), start=4):
            self.word_to_id[word] = i
            self.id_to_word[i] = word

        self.vocab_size = len(self.word_to_id)

    def encode(self, text: str) -> list[int]:
        """
        Returns token IDs for the input text.
        """
        
        unk_id = self.word_to_id[self.unk_token]
        return [ self.word_to_id.get(word, unk_id) for word in text.lower().split()]
        

    def decode(self, ids: list[int]) -> str:
        """
        Returns the decoded, space-separated text.
        """
        
        return " ".join(self.id_to_word.get(i, self.unk_token) for i in ids)
        