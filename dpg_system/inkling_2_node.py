import os
import glob
import re

from dpg_system.node import Node
from dpg_system.bonsai_2_node import BonsaiServer, Bonsai2ChatNode


def register_inkling_2_node():
    Node.app.register_node('inkling_2', Inkling2ChatNode.factory)


# repo, filename, default n_ctx. Inkling 2 Mini is Thinking Machines' looped
# mixture-of-experts (26B stored, ~3B active per token). UD-IQ4_XS is the size
# that fits the 32 GB M1 Max's Metal budget with room for context; IQ3_XXS is
# the smaller choice when the GPU is shared with rendering work. The model
# claims a 1M context; its KV cache is small (about 1.2 GB at 32K) because only
# the full-attention layers grow.
inkling_2_models = {
    'IQ4_XS': ('unsloth/Inkling-2-Mini-GGUF', 'Inkling-2-Mini-UD-IQ4_XS.gguf', 16384),
    'IQ3_XXS': ('unsloth/Inkling-2-Mini-GGUF', 'Inkling-2-Mini-UD-IQ3_XXS.gguf', 16384),
    'Q4_K_XL': ('unsloth/Inkling-2-Mini-GGUF', 'Inkling-2-Mini-UD-Q4_K_XL.gguf', 8192),
}

# the numbers the model's own chat template writes into its
# 'Thinking effort level' system message
effort_levels = {
    'none': 0.0, 'minimal': 0.1, 'low': 0.2, 'medium': 0.7,
    'high': 0.9, 'xhigh': 0.99, 'max': 0.99,
}


def find_inkling_server():
    """Locate a stock llama.cpp llama-server new enough to know the inkling2
    architecture (support landed around b12627, 2026-11-21). The
    llama-cpp-python in this environment vendors a June 2026 llama.cpp, so the
    model runs out of process exactly as bonsai_2 does."""
    override = os.environ.get('INKLING_LLAMA_SERVER')
    if override and os.path.exists(override):
        return override
    candidates = glob.glob(os.path.expanduser('~/.cache/inkling/llama-b*/llama-server'))
    candidates += glob.glob(os.path.expanduser('~/.cache/inkling/llama-b*/bin/llama-server'))
    if len(candidates) == 0:
        return None

    def build_number(path):
        found = re.search(r'llama-b(\d+)', path)
        return int(found.group(1)) if found else 0
    return max(candidates, key=build_number)


class InklingServer(BonsaiServer):
    name = 'inkling_2'

    def find_binary(self):
        return find_inkling_server()

    def missing_binary_message(self):
        return ('inkling_2: llama-server not found. Unpack a llama.cpp release'
                ' (b12627 or later, llama-bNNNNN-bin-macos-arm64.tar.gz from'
                ' https://github.com/ggml-org/llama.cpp/releases) into'
                ' ~/.cache/inkling/, or set INKLING_LLAMA_SERVER')


class Inkling2ChatNode(Bonsai2ChatNode):
    """Inkling 2 Mini, with the whole bonsai_2 interface: token-by-token
    generation, stepping and choosing, the end-of-turn ramp, scoring incoming
    text, and reading a spoken prompt as it arrives.

    What differs is the turn format. Inkling has no newlines between turns and
    no generation prompt of its own:

        <|message_system|><|content_text|>...<|end_message|>
        <|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>
        <|message_user|><|content_text|>...<|end_message|>
        <|message_model|><|content_thinking|>...<|end_message|>
        <|message_model|><|content_text|>...<|end_message|>
        <|content_model_end_sampling|>

    <|end_message|> closes the thought AND the answer, so whether it ends the
    turn depends on which one is open. Reasoning cannot be switched off in the
    model itself (effort 'none' still reasons a little); with thinking off the
    node opens the answer segment directly, the same move as bonsai_2's
    already-closed <think> block."""
    # shown in the layout in place of the tag that ends a thought
    thought_gap = '\n\n'   # this model writes no blank line of its own

    models = inkling_2_models
    default_model_key = 'IQ4_XS'
    server_class = InklingServer
    reasoning_levels = ['max', 'high', 'medium', 'low', 'minimal']
    default_reasoning = 'high'

    @staticmethod
    def factory(name, data, args=None):
        node = Inkling2ChatNode(name, data, args)
        return node

    def __init__(self, label: str, data, args):
        self.message_model_token = -1
        self.content_text_token = -1
        self.end_message_token = -1
        self.marker_tokens = set()
        super().__init__(label, data, args)

    def resolve_tokens(self, server):
        def single(text):
            tokens = server.tokenize(text, add_special=False)
            if len(tokens) != 1:
                raise RuntimeError('inkling_2: %s is not a single token (%s) - is this'
                                   ' an Inkling 2 model?' % (text, tokens))
            return int(tokens[0])
        self.message_model_token = single('<|message_model|>')
        self.content_text_token = single('<|content_text|>')
        self.end_message_token = single('<|end_message|>')
        self.think_open_token = single('<|content_thinking|>')
        # the thought closes with the same token as every other segment;
        # is_stop_token tells the two apart by what is open
        self.think_close_token = self.end_message_token
        # what the end-of-turn ramp pushes toward: closing the answer segment
        self.end_of_turn_token = self.end_message_token
        self.eos_token = single('<|content_model_end_sampling|>')
        self.stop_tokens = [self.eos_token, single('<|endoftext|>')]
        self.marker_tokens = {self.message_model_token, self.content_text_token,
                              self.think_open_token, self.end_message_token}
        self.return_token = server.tokenize('\n', add_special=False)[-1]
        self.double_return_token = server.tokenize('\n\n', add_special=False)[-1]

    def thought_tokens(self):
        return (self.think_close_token, self.think_open_token,
                self.marker_tokens - {self.think_close_token})

    def is_stop_token(self, token):
        if token == self.end_message_token:
            # inside the thought it only ends the thought
            return not self.in_thinking
        return token in self.stop_tokens

    def emit_token(self, token_id, token_string):
        """The segment markers are structure, not text: they go out of
        token_out but never into the text, thinking or layout outlets. The
        thought's closing <|end_message|> still goes through the base class,
        which is what switches the routing over to the answer."""
        if token_id == self.think_open_token:
            # the model opened another thought on its own
            self.in_thinking = True
        if token_id in self.marker_tokens and token_id != self.think_close_token:
            self.token_out.send(token_id)
            return
        if token_id == self.think_close_token and not self.in_thinking:
            # an answer segment closing mid-stream (only reachable by stepping
            # past a stop): structure, not text
            self.token_out.send(token_id)
            return
        super().emit_token(token_id, token_string)

    def effort_value(self):
        if not self.thinking():
            return 0.0
        return effort_levels.get(self.reasoning_effort(), 0.9)

    def user_turn_prefix(self):
        """Close the model's previous turn, add the system block when one is
        due, then open the user's turn. The previous turn usually stopped just
        before its answer's <|end_message|>, since that is a stop token."""
        prefix = ''
        if len(self.context_tokens) > 0:
            if self.context_tokens[-1] != self.end_message_token:
                prefix += '<|end_message|>'
            prefix += '<|content_model_end_sampling|>'
        sys_block = ''
        if self.new_system_prompt:
            self.new_system_prompt = False
            body = self.system_prompt.strip()
            if body:
                sys_block = '<|message_system|><|content_text|>' + body + '<|end_message|>'
            effort = self.effort_value()
            # the template prints 0.0 as '0' and everything else as python does
            effort_text = '0' if effort == 0.0 else str(effort)
            sys_block += ('<|message_system|><|content_text|>Thinking effort level: '
                          + effort_text + '<|end_message|>')
        return prefix + sys_block + '<|message_user|><|content_text|>'

    def generation_prompt(self):
        """Close the user turn and open the model's, into either a thought or
        straight into the answer."""
        if self.thinking():
            self.in_thinking = True
            return '<|end_message|><|message_model|><|content_thinking|>'
        self.in_thinking = False
        return '<|end_message|><|message_model|><|content_text|>'

    def strip_previous_thinking(self):
        """Drop earlier turns' thoughts: <|content_thinking|> ... <|end_message|>,
        with the <|message_model|> header before it when the answer carries its
        own header (so the turn stays well formed). A thought the turn ended in
        is dropped to the end along with its header."""
        if self.keep_thinking():
            return
        tokens = self.context_tokens
        spans = []
        opened_at = None
        for index, token in enumerate(tokens):
            if token == self.think_open_token:
                opened_at = index
            elif token == self.end_message_token and opened_at is not None:
                start = opened_at
                end = index + 1
                if (start > 0 and tokens[start - 1] == self.message_model_token
                        and end < len(tokens) and tokens[end] == self.message_model_token):
                    start -= 1
                spans.append((start, end))
                opened_at = None
        if opened_at is not None:
            start = opened_at
            if start > 0 and tokens[start - 1] == self.message_model_token:
                start -= 1
            spans.append((start, len(tokens)))
        for start, end in reversed(spans):
            del tokens[start:end]
