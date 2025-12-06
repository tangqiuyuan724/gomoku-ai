# -*- coding: utf-8 -*-
# 文件名: game.py

import numpy as np

class Board(object):
    """
    棋盘逻辑类
    职责：维护棋盘状态、执行落子、判断胜负
    """

    def __init__(self, width=15, height=15, n_in_row=5):
        self.width=width
        self.height=height
        self.n_in_row=n_in_row # 胜利条件：5子连珠
        self.players=[1,2] # 玩家ID: 1是黑棋, 2是白棋

        # --- 核心状态存储 ---
        # 使用字典存储状态: key=位置索引(0-224), value=玩家ID
        # 对于 MCTS 这种稀疏搜索，字典比大数组（为稠密搜索设计）查找稍快，且易于维护
        # 很多局面只下几步棋，只关注特定的点
        self.states = {}

        # 记录当前该谁下 (默认玩家1先手)
        self.current_player=self.players[0]

        # 记录当前还有哪些位置是空的 (0-224的列表)
        self.available=list(range(self.width*self.height))

        # 记录最后一步落在哪里 (用于构建神经网络的特征输入)
        self.last_move = -1

    def init_board(self, start_player=0):
        """重置棋盘，开始新的一局"""
        if self.width < self.n_in_row or self.height < self.n_in_row:
            raise Exception('棋盘太小，无法进行游戏 (Board width and height can not be less than %d)' % self.n_in_row)
            
        self.current_player = self.players[start_player]

    def move_to_location(self,move):
        """
        [工具方法]
        将一维索引 (0-224) 转换为二维坐标 [h, w]
        例如: 在15x15棋盘上, 15 -> [1, 0] (第二行第一列)
        """
        h=move//self.width
        w=move%self.width
        return [h,w]

    def location_to_move(self,location):
        """
        [工具方法]
        将二维坐标 [h, w] 转换为一维索引
        """
        if len(location)!=2:
            return -1
        h=location[0]
        w=location[1]
        move=h*self.width+w
        # 检查是否越界
        if move not in range(self.width * self.height):
            return -1
        return move

    def current_state(self):
        """
        [AI 接口 - 关键]
        将当前的棋盘状态转化为神经网络能理解的矩阵 (Tensor) 形式。
        
        返回: 
            4个平面 (4, Width, Height) 的 numpy 数组
            [0]: 当前玩家的棋子位置 (有子为1, 无子为0)
            [1]: 对手玩家的棋子位置
            [2]: 上一步落子的位置 (全0，只有last_move处为1)
            [3]: 当前玩家是谁 (如果是先手方全1，后手方全0，或者反之，用于告诉AI谁先谁后)
        """
        # 初始化 4个 15x15 的全0矩阵
        square_state = np.zeros((4,self.width,self.height))

        if self.states:
            # moves: 所有的落子位置 (key)
            # players: 对应位置是谁下的 (value)
            # 把字典里的 (位置, 玩家) 混合在一起的数据，拆分成两个独立的数组：一个全是位置，一个全是玩家。
            moves,players=np.array(list(zip(*self.states.items())))

            move_curr=moves[players==self.current_player] # 挑出当前玩家的子
            move_oppo=moves[players!=self.current_player] # 挑出对手的子

            # --- 平面 0: 当前玩家的棋子 ---
            # numpy 的高级索引，把对应坐标设为 1.0
            square_state[0][move_curr // self.width, move_curr%self.width]=1.0

            # --- 平面 1: 对手玩家的棋子 ---
            square_state[1][move_oppo // self.width, move_oppo % self.width]=1.0

            # --- 平面 2: 上一步落子位置 ---
            if self.last_move != -1:
                square_state[2][self.last_move // self.width, self.last_move % self.width]=1.0

        # --- 平面 3: 颜色提示 ---
        if len(self.states)%2==0:
            square_state[3][:,:]=1.0 # 如果步数是偶数，说明是黑棋(先手)的回合

        return square_state

    def do_move(self,move):
        """
        执行一步落子
        """
        self.states[move]=self.current_player
        self.available.remove(move) # 从可用列表中移除

        # 切换玩家 (1变2, 2变1)
        self.current_player=(
            self.players[0] if self.current_player == self.players[1]
            else self.players[1]
        )
        self.last_move=move

    def has_a_winner(self):
        """
        [规则核心] 判断有没有人赢
        逻辑：以所有已落子的点为中心，向四个方向（横、竖、左斜、右斜）检查有没有连成5个
        """
        width = self.width
        height = self.height
        states = self.states
        n = self.n_in_row

        # 只检查棋盘上已经有棋子的位置
        moved=list(set(range(width*height))-set(self.available))

        # 如果总步数都不够 2*n-1 (比如五子棋至少要下9步才可能有人赢)，直接返回
        if len(moved)<n*2-1:
            return False,-1

        for m in moved:
            h=m//width
            w=m%width
            player = states[m]

            # 1. 横向检查 (Horizontal)
            # 如果右边还有 n-1 个位置，且这 n 个位置都是同一个人的子
            if (w in range(width-n+1) and len(set(states.get(i,-1) for i in range(m,m+n)))==1):
                return True,player

            # 2. 纵向检查 (Vertical)
            if (h in range(height-n+1) and len(set(states.get(i,-1) for i in range(m,m+n*width,width)))==1):
                return True,player

            # 3. 左斜检查 / (Diagonal /)
            # 注意：左斜意味着行增加，列也增加 (m + width + 1)
            if (w in range(width - n + 1) and h in range(height - n + 1) and
                    len(set(states.get(i, -1) for i in range(m, m + n * (width + 1), width + 1))) == 1):
                return True, player

            # 4. 右斜检查 \ (Diagonal \)
            # 注意：右斜意味着行增加，列减小 (m + width - 1)
            if (w in range(n - 1, width) and h in range(height - n + 1) and
                    len(set(states.get(i, -1) for i in range(m, m + n * (width - 1), width - 1))) == 1):
                return True, player

        return False,-1

    def game_end(self):
        """
        判断游戏是否结束（有人赢了，或者平局）
        返回: (是否结束, 赢家)
              赢家为 -1 表示平局
        """
        win, winner=self.has_a_winner()
        if win:
            return True, winner
        elif not len(self.available):
            return True, -1
        return False, -1

    def get_current_player(self):
        return self.current_player

if __name__=='__main__':
    # 1. 初始化
    board = Board(width=8, height=8,n_in_row=5)
    board.init_board()
    print("initialize successfully")

    # 2. 测试坐标转换
    idx=board.location_to_move([2,3])
    print(f"location [2,3] -> move: {idx}")
    coord=board.move_to_location(idx)
    print(f"move {idx} -> location: {coord}")

    # 3. 模拟下棋 (模拟一个 5 子连珠)
    print("\n starting simulating black player wins.")
    # 黑棋下 (0,0), (0,1), (0,2), (0,3), (0,4)
    # 白棋随便下在第二行
    moves = [
        ([0, 0], [1, 0]),
        ([0, 1], [1, 1]),
        ([0, 2], [1, 2]),
        ([0, 3], [1, 3]),
        ([0, 4], [1, 4]),  # 这一步黑棋应该赢
    ]

    for black_move, white_move in moves:
        # 黑棋落子
        b_idx=board.location_to_move(black_move)
        board.do_move(b_idx)
        end,winner=board.game_end()
        if end:
            print(f"game over! winner is {winner}")
            break

        # 白棋落子
        w_idx = board.location_to_move(white_move)
        board.do_move(w_idx)

    # 4. 测试 AI 特征提取
    state = board.current_state()
    print(f"\nAI features matrix shape: {state.shape}")
    print("(4, 8, 8) is expected as we are testing with 8x8 board.")