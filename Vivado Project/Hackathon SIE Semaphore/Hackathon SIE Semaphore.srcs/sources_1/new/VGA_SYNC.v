`timescale 1ns / 1ps
module VGA_SYNC(
    input  wire        clk,       
    input  wire        rst,       
    output reg         hsync,
    output reg         vsync,
    output wire        video_on,  
    output wire [10:0] pixel_x,   
    output wire [9:0]  pixel_y    
);
    
    localparam H_VISIBLE = 800;
    localparam H_FRONT   = 40;
    localparam H_SYNC    = 128;
    localparam H_BACK    = 88;
    localparam H_TOTAL   = 1056; 
    localparam V_VISIBLE = 600;
    localparam V_FRONT   = 1;
    localparam V_SYNC    = 4;
    localparam V_BACK    = 23;
    localparam V_TOTAL   = 628;  
    reg [10:0] h_cnt = 0;
    reg [9:0]  v_cnt = 0;
    
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            h_cnt <= 0;
            v_cnt <= 0;
        end else begin
            if (h_cnt == H_TOTAL - 1) begin
                h_cnt <= 0;
                if (v_cnt == V_TOTAL - 1)
                    v_cnt <= 0;
                else
                    v_cnt <= v_cnt + 1'b1;
            end else begin
                h_cnt <= h_cnt + 1'b1;
            end
        end
    end
    
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            hsync <= 1'b0;
            vsync <= 1'b0;
        end else begin
            hsync <= (h_cnt >= (H_VISIBLE + H_FRONT)) &&
                     (h_cnt <  (H_VISIBLE + H_FRONT + H_SYNC));
            vsync <= (v_cnt >= (V_VISIBLE + V_FRONT)) &&
                     (v_cnt <  (V_VISIBLE + V_FRONT + V_SYNC));
        end
    end
    assign video_on = (h_cnt < H_VISIBLE) && (v_cnt < V_VISIBLE);
    assign pixel_x  = h_cnt;
    assign pixel_y  = v_cnt;
endmodule