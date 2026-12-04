`timescale 1ns / 1ps
module main(
    input  wire       CLK100MHZ,
    output wire [3:0] VGA_R,
    output wire [3:0] VGA_G,
    output wire [3:0] VGA_B,
    output wire       VGA_HS,
    output wire       VGA_VS
);
    wire clk_40mhz;
    wire clk_locked;
    wire video_on;
    wire [10:0] pixel_x;
    wire [9:0]  pixel_y;
    
    clk_wiz_0 clock_gen (
        .clk_in1  (CLK100MHZ),
        .clk_out1 (clk_40mhz),
        .locked   (clk_locked)
    );
    
    VGA_SYNC vga_ctrl (
        .clk      (clk_40mhz),
        .rst      (~clk_locked), 
        .hsync    (VGA_HS),
        .vsync    (VGA_VS),
        .video_on (video_on),
        .pixel_x  (pixel_x),
        .pixel_y  (pixel_y)
    );
    
    
    assign VGA_R = video_on ? 4'hF : 4'h0;
    assign VGA_G = video_on ? 4'hF : 4'h0;
    assign VGA_B = video_on ? 4'hF : 4'h0;
endmodule