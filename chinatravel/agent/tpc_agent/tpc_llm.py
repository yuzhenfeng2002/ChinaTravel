
class TPCLLM:
    def __init__(self):
        self.name = "EmptyLLM"
        self.input_token_count = 0
        self.output_token_count = 0
        self.input_token_maxx = 0

    def __call__(self, messages, one_line=True, json_mode=False):
        return self._get_response(messages, one_line, json_mode)

    def _get_response(self, messages, one_line, json_mode):
        return "Empty LLM response"
