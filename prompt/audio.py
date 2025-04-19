from libs.easy_llm.prompts.base import PromptBase


class ChatRoundEnd(PromptBase):
    prompt = '''
    # 任务
    你输出 0 or 1，判断用户的话是否说完。
    # 用户说的话
    {text}
    '''
    output = '''
    # 输出要求
    0表示没说完，1表示说完了。
    为了追求回复速度，不要输出任何解释。
    '''
