import mlx.core as mx
from mlx_lm.models.cache import KVCache
from tokenizers.decoders import DecodeStream

from base_station.non_expert_parts import NonExpertParts, next_token_logits


MAX_NEW_TOKENS = 100


def main():
    model = NonExpertParts()

    while True:
        try:
            prompt = input("\nEnter a prompt (or exit): ").strip()
        except EOFError:
            break

        if prompt.lower() == "exit":
            break

        token_ids = model.tokenizer.encode(prompt, add_special_tokens=False)
        if not token_ids:
            continue

        decoder = DecodeStream(skip_special_tokens=True)
        cache = [KVCache() for _ in range(model.num_layers)]

        for _ in range(MAX_NEW_TOKENS):
            logits = next_token_logits(model, token_ids, cache=cache)
            next_id = int(mx.argmax(logits).item())

            if next_id == model.tokenizer.eos_token_id:
                break

            token_ids = [next_id]
            text = decoder.step(model.tokenizer.backend_tokenizer, next_id)
            if text:
                print(text, end="", flush=True)

        print(flush=True)


if __name__ == "__main__":
    main()
