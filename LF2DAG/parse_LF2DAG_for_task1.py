import re
from typing import Dict, List, Tuple, Any, Set

# Extracts DAG source-node for Task 1 prompts.
class LFSourceExtractor:
    # Initializes the source-node set for one LF conversion.
    def __init__(self):

        self.leaf_nodes: Set[str] = set()

    # Parses normalized LF text into a nested list representation.
    def _lisp_to_nested_list(self, lisp_string: str):
        token_pattern = re.compile(r'(\[.*?\]|\".*?\"|\(|\)|[^\s()]+)')
        tokens = token_pattern.findall(lisp_string)

        if not tokens:
            raise ValueError("Input string is empty or invalid")

        def parse_from_tokens(token_list):
            if not token_list:
                raise ValueError("Mismatched parentheses: unexpected end of input")
            token = token_list.pop(0)
            if token == '(':
                new_list = []
                while token_list and token_list[0] != ')':
                    new_list.append(parse_from_tokens(token_list))
                if not token_list or token_list[0] != ')':
                    raise ValueError("Mismatched parentheses: opening bracket has no closing bracket")
                token_list.pop(0)
                return new_list
            elif token == ')':
                raise ValueError("Mismatched parentheses: unexpected closing bracket")
            else:
                return token
        result = parse_from_tokens(tokens)
        if tokens:
            raise ValueError("Mismatched parentheses: too many closing brackets at the end")
        return result

    # Formats relation, entity, and literal tokens for prompt output.
    def _format_string_node(self, node: str) -> str:
        if node.startswith('[') and node.endswith(']'):
            return node

        if (node.startswith('"') and node.endswith('"')):
            return node

        if node.upper() == 'NOW' or node.isnumeric():
            return node.upper()

        if node in ('ge', 'gt', 'le', 'lt'):
            return node

        if node.upper() == 'R':
            return 'R'

        if node.upper() in ('JOIN', 'AND', 'OR', 'TC', 'ARGMIN', 'ARGMAX'):
             return node.upper()

        if '.' in node and not node.startswith('['):
             parts = node.split('.')
             return f"[ { ' , '.join(parts) } ]"

        return node

    # Serializes a nested LF node back into normalized text.
    def _serialize_node(self, node: Any) -> str:
        if isinstance(node, str):
            return self._format_string_node(node)

        if isinstance(node, (list, tuple)):
            serialized_children = [self._serialize_node(child) for child in node]
            return f"( {' '.join(serialized_children)} )"

        return str(node)

    # Finds non-nested atomic source nodes in the LF DAG.
    def _find_leaves(self, node: Any):
        if isinstance(node, str):
            return

        has_true_sub_expression = False
        children_nodes = []

        for arg in node[1:]:
            if isinstance(arg, (list, tuple)):

                if arg[0].upper() == 'R' and len(arg) == 2 and isinstance(arg[1], str):
                    continue

                has_true_sub_expression = True
                children_nodes.append(arg)

        if has_true_sub_expression:

            for child in children_nodes:
                self._find_leaves(child)
            return

        else:

            is_starting_node = False
            for arg in node[1:]:

                if isinstance(arg, str):

                    if (arg.startswith('[') and arg.endswith(']')):
                        is_starting_node = True
                        break

                    if (arg.startswith('"') and arg.endswith('"')):
                        is_starting_node = True
                        break

                    if arg.upper() == 'NOW' or arg.isnumeric():
                        is_starting_node = True
                        break

            if is_starting_node:

                self.leaf_nodes.add(self._serialize_node(node))

            return

    # Returns the sorted source-node set for one normalized LF.
    def convert(self, normalized_lf_string: str) -> str:
        self.leaf_nodes = set()

        try:
            parsed_lf = self._lisp_to_nested_list(normalized_lf_string)
        except ValueError as e:
            return f"LF Parsing error: {e}"

        self._find_leaves(parsed_lf)

        sorted_leaves = sorted(list(self.leaf_nodes))

        if not sorted_leaves:

            has_true_sub_expression = False
            for arg in parsed_lf[1:]:
                if isinstance(arg, (list, tuple)):

                    if arg[0].upper() == 'R' and len(arg) == 2 and isinstance(arg[1], str):
                         continue
                    has_true_sub_expression = True
                    break

            if not has_true_sub_expression:

                is_starting_node = False
                for arg in parsed_lf[1:]:
                    if isinstance(arg, str) and ((arg.startswith('[') and arg.endswith(']')) or (arg.startswith('"') and arg.endswith('"')) or arg.upper() == 'NOW' or arg.isnumeric()):
                        is_starting_node = True
                        break
                if is_starting_node:
                    return self._serialize_node(parsed_lf)

            return "No starting node was found (this could be an error or an empty LF)."

        return "\n".join(sorted_leaves)

if __name__ == '__main__':
    extractor = LFSourceExtractor()

    print("="*30)
    print("     Test 1: Justin Bieber example")
    print("="*30)

    jb_lf_normalized = '( AND ( JOIN [ people , person , gender ] [ Male ] ) ( JOIN ( R [ people , sibling relationship , sibling ] ) ( JOIN ( R [ people , person , sibling s ] ) [ Justin Bieber ] ) ) )'

    leaf_output_1 = extractor.convert(jb_lf_normalized)

    print("--- Input normalized LF ---")
    print(jb_lf_normalized)
    print("\n" + "--- Task 1: source-node set ---")
    print(leaf_output_1)

    print("\n" + "="*30)
    print("     Test 2: Arizona example (modified)")
    print("="*30)

    country_lf_normalized = '( AND ( JOIN [ base , biblioness , bibs location , loc type ] \"Country\" ) ( JOIN ( R [ location , location , containedby ] ) [ Grand Bahama ] ) )'

    leaf_output_2 = extractor.convert(country_lf_normalized)

    print("--- Input normalized LF ---")
    print(country_lf_normalized)
    print("\n" + "--- Task 1: source-node set ---")
    print(leaf_output_2)

    print("\n" + "="*30)
    print("     Test 3: Dominican Republic example")
    print("="*30)

    suarez_lf_normalized = '( JOIN ( R [ government , government position held , office holder ] ) ( TC ( AND ( JOIN [ government , government position held , basic title ] [ President ] ) ( JOIN ( R [ government , governmental jurisdiction , governing officials ] ) [ Dominican Republic ] ) ) [ government , government position held , from ] 2010 ) )'

    leaf_output_3 = extractor.convert(suarez_lf_normalized)

    print("--- Input normalized LF ---")
    print(suarez_lf_normalized)
    print("\n" + "--- Task 1: source-node set ---")
    print(leaf_output_3)

    print("\n" + "="*30)
    print("     Test 4: ARGMIN example")
    print("="*30)

    argmin_lf_normalized = '( ARGMIN ( JOIN [ location.location.contains ] [ Europe ] ) [ location.statistical_region.area ] )'

    leaf_output_4 = extractor.convert(argmin_lf_normalized)

    print("--- Input normalized LF ---")
    print(argmin_lf_normalized)
    print("\n" + "--- Task 1: source-node set ---")
    print(leaf_output_4)

    print("\n" + "="*30)
    print("     Test 5: TC-only example")
    print("="*30)

    tc_only_lf = '( AND ( TC [ hahaha ] [ time.event.start_date ] 2010 ) ( ARGMIN [ Europe ] [ location.statistical_region.area ] ) )'

    leaf_output_5 = extractor.convert(tc_only_lf)

    print("--- Input normalized LF ---")
    print(tc_only_lf)
    print("\n" + "--- Task 1: source-node set ---")
    print(leaf_output_5)
