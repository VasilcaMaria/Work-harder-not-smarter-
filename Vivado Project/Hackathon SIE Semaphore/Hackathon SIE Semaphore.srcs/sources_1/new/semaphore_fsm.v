`timescale 1ns / 1ps
module semaphore_fsm (
    input  wire       clk,         
    input  wire       rst,         
    output reg  [1:0] state,       
    output reg  [3:0] tens,        
    output reg  [3:0] ones,        
    output reg        sec_updated  
);
    localparam STATE_RED    = 2'd0;
    localparam STATE_YELLOW = 2'd1;
    localparam STATE_GREEN  = 2'd2;
    
    localparam ONE_SEC_MAX  = 26'd39_999_999;
    reg [25:0] sec_cnt = 26'd0;
    wire sec_tick = (sec_cnt == ONE_SEC_MAX);
    always @(posedge clk or posedge rst) begin
        if (rst)
            sec_cnt <= 26'd0;
        else if (sec_tick)
            sec_cnt <= 26'd0;
        else
            sec_cnt <= sec_cnt + 26'd1;
    end
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            state       <= STATE_RED;
            tens        <= 4'd6;
            ones        <= 4'd0;
            sec_updated <= 1'b0;
        end else begin
            sec_updated <= sec_tick; 
            if (sec_tick) begin
                if (tens == 4'd0 && ones == 4'd1) begin
                    case (state)
                        STATE_RED: begin
                            state <= STATE_YELLOW;
                            tens  <= 4'd0;
                            ones  <= 4'd5;
                        end
                        STATE_YELLOW: begin
                            state <= STATE_GREEN;
                            tens  <= 4'd6;
                            ones  <= 4'd0;
                        end
                        default: begin
                            state <= STATE_RED;
                            tens  <= 4'd6;
                            ones  <= 4'd0;
                        end
                    endcase
                end else if (ones == 4'd0) begin
                    ones <= 4'd9;
                    tens <= tens - 4'd1;
                end else begin
                    ones <= ones - 4'd1;
                end
            end
        end
    end
endmodule